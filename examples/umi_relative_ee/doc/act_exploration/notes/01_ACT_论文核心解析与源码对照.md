# ACT（Action Chunking with Transformers）论文核心解析与源码对照

> **论文原文**：*Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware*（RSS 2023, [arXiv:2304.13705](https://arxiv.org/abs/2304.13705)）
> **本地 PDF**：[papers/ACT_2304.13705.pdf](https://arxiv.org/abs/2304.13705)
> **官方代码**：[code/act/](https://github.com/tonyzhaozh/act)（来源：[tonyzhaozh/act](https://github.com/tonyzhaozh/act)）
> **参考解析**：[Seeed Wiki 论文精读](https://wiki.seeedstudio.com/cn/robotics/paper_reading_act)、[HuggingFace LeRobot ACT 文档](https://huggingface.co/docs/lerobot/en/act)、[Vizuara ACT 拆解](https://vizuara.substack.com/p/how-does-act-action-chunking-with)

---

## 一、核心动机：为什么精细双臂操作难？

精细操作（如撕胶带、装电池、开调味杯、拉自封袋、穿魔术贴）依赖高频闭环视觉反馈和毫米级手眼协调。传统的端到端行为克隆（Behavioral Cloning, BC）面临两大痛点：

1. **复合误差（Compounding Errors）**：单步预测 $\pi_\theta(a_t \mid s_t)$ 中每一步的微小误差会不断累积，把机器人推入训练集未见过的状态分布，从而导致后续预测迅速崩坏。
2. **人类演示的非平稳性与多模态性（Non-stationarity & Multimodality）**：人类遥操作中存在停顿、犹豫，且完成同一任务可能存在多种合理轨迹（例如从左绕或从右绕）。若直接用 L1/L2 回归拟合多模态动作，模型会输出“平均动作”，导致既不往左也不往右、直接撞上障碍物。

ACT 用三个紧密配合的设计解决了这两个问题：**Action Chunking（动作分块）** + **Temporal Ensembling（时间集成）** + **CVAE（条件变分自编码器）**。

---

## 二、三大核心机制

### 1. Action Chunking（动作分块）
- 模型不再单步预测 $a_t$，而是一次性预测未来连续 $k$ 步的动作序列：
  $$\pi_\theta(a_{t:t+k} \mid o_t, q_t)$$
- **作用**：
  - 将任务的有效决策视野（effective horizon）缩短为原来的 $1/k$，大幅缓解复合误差；
  - 让模型能够把人类演示中的短暂停顿吸收在 chunk 上下文中，避免模型卡死在停顿帧。
- **权衡**：$k$ 太小无法充分抑制误差累积；$k$ 太大则开环时间过长，面对环境突发变化反应迟钝。论文在 50Hz 控制频率下默认取 `chunk_size = 100`（约 2 秒，官方后续调参建议按任务调整到约 1 秒动作时长）。

### 2. Temporal Ensembling（时间集成）
- 若每隔 $k$ 步才重新查询一次策略，chunk 交界处容易产生机械臂抖动。
- **做法**：每个时间步 $t$ 都查询策略预测一个新的 chunk，因此同一时间步 $t$ 会积累来自过去多个时刻的预测动作 $\{A_i\}$，对其做指数加权平均：
  $$w_i = \exp(-m \cdot i)$$
  其中 $i=0$ 对应最早的预测（或按实现中最新/最旧权重衰减，$m$ 越小历史权重越高，轨迹越平滑，但响应滞后也越大）。
- **注意**：在推理算力受限或机器人移动变慢时，作者在官方调参指南中反而建议**关闭 `temporal_agg`**，改为调大查询间隔直接开环执行一段 chunk。

### 3. CVAE（Conditional VAE）建模多模态演示
- **训练阶段**：引入一个额外的 Transformer Encoder 作为 **CVAE Encoder**，输入为 `[CLS]` token + 当前关节位置 $q_t$ + 真实动作序列 $a_{t:t+k}$（**注意：CVAE Encoder 不输入图像**，仅用来压缩动作“风格”并加快训练）。取 `[CLS]` 位置的输出映射出潜在风格变量 $z$ 的均值 $\mu$ 与对数方差 $\log\sigma^2$，通过重参数化采样 $z$。
- **策略解码（CVAE Decoder）**：将多视角图像特征、当前关节状态 $q_t$ 以及风格隐变量 $z$ 一并送入主 Transformer Encoder 做跨模态融合，再由类似 **DETR** 的非因果（non-causal）Transformer Decoder 用 $k$ 个可学习位置查询向量（`query_embed`）一次性并行交叉注意力输出 $k$ 步动作。
- **推理阶段**：**丢弃 CVAE Encoder**，直接将风格变量设为先验均值 $z = \mathbf{0}$，保证推理确定性且轻量。

---

## 三、数据流与官方源码精确对照（`code/act/`）

下面把论文结构逐行映射到已克隆的官方仓库 [code/act/](https://github.com/tonyzhaozh/act)：

| 模块 | 论文描述 | 源码位置 | 关键实现细节 |
| :--- | :--- | :--- | :--- |
| **策略封装与损失** | L1 重建损失 + $\beta \cdot \text{KL}$ 散度 | [code/act/policy.py:18-38](https://github.com/tonyzhaozh/act/blob/main/policy.py) | 图像做 ImageNet 归一化；计算 `all_l1 * ~is_pad` 的掩码 L1 损失（`policy.py:30-31`），总损失 `l1 + kl * kl_weight`（默认 `kl_weight=10`） |
| **CVAE Encoder** | 输入 `[CLS], qpos, actions`，输出 $\mu, \log\sigma^2$ | [code/act/detr/models/detr_vae.py:88-115](https://github.com/tonyzhaozh/act/blob/main/detr/models/detr_vae.py) | 隐变量维度 `latent_dim = 32`（`detr_vae.py:67`）；训练时重参数化采样，推理时 `torch.zeros([bs, 32])`（`detr_vae.py:113`） |
| **视觉主干网络** | ResNet-18 提取多视角特征 | [code/act/detr/models/detr_vae.py:118-130](https://github.com/tonyzhaozh/act/blob/main/detr/models/detr_vae.py) | 每张 $480 \times 640$ 图像提取 $15 \times 20 \times 512$（300 tokens）；**源码第 121 行硬编码所有相机共享 `self.backbones[0]`**，多视角沿宽度维拼接 |
| **本体状态注入（State）** | 14 维双臂关节位置投影为 1 个 512 维 token | [code/act/detr/models/detr_vae.py:58, 127](https://github.com/tonyzhaozh/act/blob/main/detr/models/detr_vae.py) | `input_proj_robot_state = nn.Linear(14, hidden_dim)`，与 `latent_input`（1 token）和视觉 tokens（如 4 相机共 1200 tokens）一起送入 Transformer |
| **DETR Decoder** | $k$ 个可学习 query 并行输出 chunk | [code/act/detr/models/detr_vae.py:54, 131-139](https://github.com/tonyzhaozh/act/blob/main/detr/models/detr_vae.py) | 无因果掩码，一次性并行预测 `a_hat`（形状 `bs × chunk_size × 14`）和 `is_pad_hat` |

---

## 四、值得后续深挖的切入点（与本目录其他文献衔接）

从 [detr_vae.py:127](https://github.com/tonyzhaozh/act/blob/main/detr/models/detr_vae.py) 可以看到，本体状态 `qpos` 在 ACT 中通过一个极简的线性层直接投影成 1 个 token，与多达 300~1200 个视觉 token 并列进入 Transformer Encoder：
1. **信息密度不对等**：1 个低维干净的 `qpos` token 包含了机械臂当前绝对位姿（与演示轨迹高度相关），而视觉信息分散在数百个高维噪声像素 token 中。这正是后续三篇“State / Proprioception 失效机理”论文（详见 [02_是否真的需要State_深度解读.md](./02_是否真的需要State_深度解读.md)）剖析的核心矛盾。
2. **动作空间选择**：原版 ACT 采用**绝对关节位置（absolute joint position）**作为输出目标；而后续关于空间/高度泛化的研究发现，一旦去掉 state，是否采用**相对末端位姿（relative EEF）**会决定策略能否泛化。
3. **训练动态与收敛**：官方发现即使 L1 loss 早已进入平台期，继续训练 3~4 倍时长，真机/仿真成功率与轨迹平滑度仍会显著提升——这背后与视觉特征是否真正学到位有关。
