# ACT CVAE 视觉条件化与 `ee_pair` 统计量修复技术说明

> **面向读者**：项目开发者及笔记本端协作 Agent  
> **涉及提交（分支 `dev/szn`）**：
> - `c224cc62` — `fix(umi): align ee_pair stats with observation.ee and default ACT rot6d identity norm`
> - `665e1d6d` — `feat(act): add optional visual conditioning to CVAE encoder`
>
> **一句话总结**：在 UMI 相对末端位姿范式下，20D `observation.state` 几乎不含空间上下文，导致原版 ACT 中“省略视觉的 CVAE 编码器” $q_\phi(z \mid s_t, a_{t:t+k})$ 的隐含前提失效；本次改动以零新增参数的方式为其补齐了可选的视觉条件输入（默认关闭以保持向后兼容），并同步修复了 `8d7583a` 迁移新 `ee_pair` 链时遗漏的归一化统计量 1 帧错位 Bug。

> **更新（2026-12-05，台式机）**：本文 §1.1 末尾说原版 ALOHA 中 $z$ “真正编码节奏偏移和局部多峰风格”，这一说法没有得到实测支持。在 ACT 论文的仿真数据与真机 thread_velcro 数据上，kl 权重为 10 或 1 时 KL 都接近 0，解码器对 $z$ 几乎没有响应；去掉 KL 惩罚后 $z$ 抄写的是动作本身。独立研究（Kang，arXiv:2609.16745）结论相同，其实验还显示“只给编码器输入图像特征”不足以让 $z$ 有用。当前结论、数据与文献见 [`act_exploration/README.md`](act_exploration/README.md) 与 [`act_exploration/desktop_log.md`](act_exploration/desktop_log.md)。§4 的对照实验矩阵仍然有效，结果请记录到 [`act_exploration/laptop_log.md`](act_exploration/laptop_log.md)。

---

## 1. 核心理论动机：为什么 UMI 相对位姿下的 CVAE 编码器需要视觉条件？

### 1.1 原版 ACT（ALOHA, arXiv:2304.13705）省略视觉的隐含前提

在条件变分自编码器（CVAE）框架下，给定当前观测 $o_t = (o_t^{\text{img}}, s_t)$ 生成未来动作块 $a_{t:t+k}$，变分下界（ELBO）对应的**理论最优变分后验**应当同时条件化在全部条件变量与目标动作上：

$$q_\phi(z \mid o_t^{\text{img}}, s_t, a_{t:t+k})$$

其中隐变量 $z$ 的职责是吸收**在给定当前观测条件 $o_t$ 之后仍然无法被唯一确定的多峰随机残差**（例如同一场景下的多种可行抓取路径、人类遥操的起手延迟与节奏快慢）。

然而，ACT 原论文为了节省训练开销，在 CVAE 编码器中**刻意省去了图像输入**，将其简化为：

$$q_\phi(z \mid s_t, a_{t:t+k})$$

这一简化在原版 ALOHA 设定下之所以能够有效工作，依赖于一个关键但未明说的隐含前提：**原版 ALOHA 的 $s_t$ 是 14-DoF 绝对关节位姿，且采集环境高度固定（桌面高度不变、物体仅沿 15 cm 白线做 1D 随机化、起手位姿近乎一致）**。

我们在 ALOHA 官方真机数据集上做了定量验证（基于 80/20 划分未见测试演示，仅以当前帧 14 维关节角 $q_t$ 做零视觉、零时间戳的 5-NN 预测未来 1 秒共 50 步动作块）：
- **`aloha_static_thread_velcro`**：纯状态预测解释方差 $R^2 = 94.2\%$，未来 1 秒平均 L1 误差仅 $2.44^\circ$/关节；
- **`aloha_static_cups_open`**：$R^2 = 88.2\%$，平均 L1 误差 $2.47^\circ$/关节；
- **`aloha_static_ziploc_slide`**：$R^2 = 74.9\%$，平均 L1 误差 $2.70^\circ$/关节；
- 经 DTW 剥离时间相位偏移后，跨演示关节空间几何路径差异直接下降约 28%–30%，平均偏差仅 $3^\circ\text{–}4^\circ$。

这与近期分析视觉-本体策略的相关文献结论完全一致：
- *Do You Need Proprioceptive States in Visuomotor Policies?*（arXiv:2509.18644）指出，绝对本体状态在常规演示中扮演了强“空间捷径（shortcut）”（Table V 显示带绝对 state 的 ACT 在高度泛化上为 `0.000`，去 state 并改用相对末端动作后提升至 `0.933`）；
- *When Would Vision-Proprioception Policies Fail in Robotic Manipulation?*（ICLR 2026, arXiv:2602.12032）进一步定位到本体状态在平顺运动阶段主导预测，视觉仅在精细接触/转折窗口起调节作用。

换言之，在原版 ALOHA 里，**仅凭绝对状态 $s_t$ 就已经确定了 75%–94% 的主干动作**，所以 $q_\phi(z \mid s_t, a_{t:t+k})$ 即使不看图像，也能大体把“主动作”扣除掉，使 $z$ 真正编码节奏偏移和局部多峰风格。

---

### 1.2 切换到 UMI 相对末端位姿后，上述前提彻底失效

在本项目的 UMI 管线中：
1. 原始 `observation.ee` 来自 ORB-SLAM3 以每条 episode 首帧为原点的位姿轨迹，不存在跨 episode 统一的世界绝对坐标；
2. 经过 `UmiEEStateStep` 转换后，喂给模型的 20D `observation.state` 实质上仅包含：
   - `[0:10]`：上一帧相对当前帧的 1 帧（~33 ms）微小相对变换 $T_t^{-1} T_{t-1}$ + 上一帧夹爪；
   - `[10:19]`：$T_t^{-1} T_t$（恒为单位变换常数，信息量为 0）；
   - `[19]`：当前夹爪开度。

因此，**$s_t$ 仅携带极短时的瞬时速度与夹爪状态，完全不包含机械臂所处空间位置或目标物体方位**。决定未来 30 步相对动作主方向的核心条件 $C$，已经从“绝对状态”完全转移到了**当前图像观测 $o_t^{\text{img}}$**。

如果 CVAE 编码器仍维持 $q_\phi(z \mid s_t, a_{t:t+k})$（看不见图像），在训练中就会产生**结构性信息错配**：
- 考虑两帧机械臂均静止（$s_t$ 相同）的样本：样本 A 中目标草莓在画面左侧（真值动作左移 5 cm），样本 B 中草莓在右侧（真值动作右移 5 cm）。
- CVAE 编码器看不到草莓位置，却直接看到了完全相反的真值动作，因此无法区分**“由视觉条件决定的确定性目标差异（单峰，应由视觉分支学习）”**与**“同一画面下的真多峰差异（如多颗草莓二选一或不同接近风格，应由 $z$ 吸收）”**。
- 这在训练中容易导致两种失衡：
  1. **后验捷径泄露**（当 `kl_weight` 偏小或训练初期）：$z$ 顺手编码了目标方向与位移幅度，降低训练 L1 损失，但推理时 $z = \mathbf{0}$，反而削弱解码器从视觉提取目标位置的激励；
  2. **后验坍缩（Posterior Collapse）**（当 `kl_weight = 10` 施加较强信息瓶颈时）：编码器无法在不违背 KL 约束的前提下分辨有效多峰信息，倾向于将 $q_\phi(z \mid s_t, a)$ 压回先验 $\mathcal{N}(0, I)$（`kld_loss -> 0`），使 ACT 实质退化为**无 CVAE 的纯视觉确定性 L1 回归**。

> **这也解释了一个重要现象**：为什么旧代码在单目标草莓抓取任务上依然能跑出不错的效果？因为单目标采摘本身高度接近**单峰映射**（给定画面，合理动作基本唯一），即便 CVAE 坍缩，纯视觉 L1 回归也能胜任；但一旦扩展到**多草莓选择、遮挡绕行或显著多模态人类演示**时，缺少视觉条件的 CVAE 将无法正确建模多峰分布。

补齐 $q_\phi(z \mid o_t^{\text{img}}, s_t, a_{t:t+k})$ 的视觉输入，正是为了恢复 ELBO 下的正确条件结构，让 CVAE 编码器先依据画面理解“主动作该往哪走”，从而只把**扣除视觉可解释部分后剩余的真多峰与风格残差**压缩进 $z$。

---

## 2. 架构实现细节（Commit `665e1d6d`）

涉及文件：`src/lerobot/policies/act/configuration_act.py`、`src/lerobot/policies/act/modeling_act.py`。

### 2.1 关键设计选择

1. **视觉特征提取前移，直接复用带 2D 位置编码的空间 Token**
   - 在 `ACT.forward()` 中，将 ResNet-18 特征提取与 `encoder_img_feat_input_proj` 1×1 投影提前到 `if has_target_actions:` 之前执行**一次**，避免重复计算视觉主干。
   - 当 `vae_encoder_use_vision=True` 时，将所有相机经投影后的空间特征 token（单目 `480×640` 为 `15×20 = 300` 个 token）及其现成的 **2D 正弦位置编码**（`encoder_cam_feat_pos_embed`）直接拼接到 `vae_encoder` 序列末尾：
     ```text
     [CLS, (robot_state), action_1 .. action_k, cam_token_1 .. cam_token_N]
     ```
   - **为何不做全局平均池化（GAP）**：GAP 具有平移不变性，会抹掉目标在画面中的 2D 空间坐标（草莓偏左与偏右池化后特征近似），无法完成条件消歧；直接复用带 2D 位置编码的 300 个空间 token 既保证与主编码器视觉表征 100% 同源，又保留完整空间方位，实测 RTX 3070 Ti（`batch=8, 480×640, chunk=30`）训练峰值显存仅 `2.58 GB`。

2. **默认开启视觉梯度隔离（`vae_encoder_detach_vision=True`）**
   - 在将 `cam_tokens` 送入 `vae_encoder` 前执行 `.detach()`：
     - **反向传播**：`vae_encoder`（KLD 及经由 $z$ 的后验路径）的梯度**不会**回传更新 `backbone`（ResNet-18）和 `encoder_img_feat_input_proj`，视觉主干权重完全由主策略编码器/解码器的动作重建损失主导更新，防止仅在训练期存在的辅助编码器带偏部署时的视觉表征；
     - **前向传播**：由于 ResNet 权重在每个 step 都会被主策略梯度正常更新，下一步训练中 `vae_encoder` 读取到的自然也是**实时同步变好的最新视觉特征**，并非冻结特征。
   - 若想对比联合反传效果，可通过 `--policy.vae_encoder_detach_vision=false` 一键关闭。

3. **零新增参数与完全向后兼容**
   - `vae_encoder_use_vision` 默认 `False`，不影响任何现有训练脚本或历史 checkpoint；
   - 即使设为 `True`，也**不增加任何新权重参数**（`state_dict` 键与原版完全一致），支持直接加载已有权重做微调对照，且已兼容多相机与无 `observation.state`（state-free）模式。
   - 推理阶段 `has_target_actions=False`，`vae_encoder` 完全不运行，**零推理延迟开销**。

---

## 3. 同步修复的两个工程问题（Commit `c224cc62`）

涉及文件：`src/lerobot/datasets/umi_relative_ee_stats.py`、`src/lerobot/datasets/factory.py`、`src/lerobot/policies/act/configuration_act.py`。

### 3.1 修复 `ee_pair` 链归一化统计量 1 帧错位 Bug
- **根因**：此前提交 `8d7583a` 将 ACT 和 Diffusion Policy 切换到 `observation.ee` 新链（`UmiEEStateStep` + `UmiEERelativeChunkStep`），但遗漏更新了 `compute_umi_relative_ee_stats()`：
  - **训练实际输入**：读 `observation.ee` 窗 `[-1 .. chunk]`，锚点 `base = ee[t]`，目标为 `ee[t+1 .. t+chunk]`（共 `chunk` 步，**不含 `t=0` 恒等零位移帧**，最远到 `+chunk` 步），且 `t=0` 时前导帧复制首帧（零速）。
  - **旧统计量计算**：仍在读 `action` 列（即左移 1 帧的副本），`targets[:, 0] == base` 混入了恒等零位移帧，且最远只覆盖到 `+(chunk-1)` 步。
- **修复方式**：
  - `compute_umi_relative_ee_stats()` 新增 `use_ee_column: bool = False` 参数；当 `use_ee_column=True` 时，直接读 `observation.ee` 并按 `_valid_ee_anchors()` 精确复现 `drop_n_last_frames = chunk_size` 及 `t=0` 复制填充语义（单测已验证与训练 processor 输出 **bit-exact 一致**）。
  - `datasets/factory.py` 根据 `trainable_config.observation_delta_indices` 是否包含 `"observation.ee"` 自动判定 `use_ee_column`：ACT 与 Diffusion 自动走新口径，尚未迁移的 SmolVLA / $\pi_{0.5}$ / MultiTaskDiT 保持原 `action_derived` 口径不受影响。

### 3.2 `ACTConfig.umi_rot6d_identity_norm` 默认改为 `True`
- 与 `DiffusionConfig` 保持一致（团队此前训练 ACT 已一直手动传 `true`），防止逐维 MIN_MAX 拉伸近单位矩阵的对角 rot6d 分量；
- 同时根除了一个隐蔽数值问题：20D state 后半段 `dims [10:19]` 为 $T_t^{-1} T_t$ 理论常数，但浮点矩阵乘 $R_t^T R_t$ 存在 `~5e-7` 舍入误差，在 `umi_rot6d_identity_norm=False` 且 `MIN_MAX` 仅保护 `denom == 0` 的条件下，这 6 维旋转常数会被除以 `~5e-7` 放大成 `[-1, +1]`（std ≈ 0.20）的满幅随机噪声；默认开启 identity norm 后该放大效应自动消除。

---

## 4. 给笔记本端 Agent 的实验验证与回退指引

### 4.1 推荐对照实验矩阵（在真实草莓数据上）

保持其余超参（`chunk_size=30`、数据切分、`kl_weight`、步数）完全一致：

| 组别 | 额外 CLI 参数 | 验证目的 |
| :--- | :--- | :--- |
| **Baseline（新统计量 + 无视觉 CVAE）** | *(默认即可，`umi_rot6d_identity_norm` 已默认 `True`)* | 确认 `c224cc62` 统计量修复后的新基线表现 |
| **Exp A（CVAE 接视觉 + detach）** | `--policy.vae_encoder_use_vision=true` | **核心实验**：验证视觉条件化对 `kld_loss`、多峰建模与真机成功率的影响 |
| **Exp B（CVAE 接视觉 + 允许反传）** | `--policy.vae_encoder_use_vision=true --policy.vae_encoder_detach_vision=false` | 对比后验梯度是否干扰或有助于 ResNet 表征 |
| **Exp C（无 CVAE 纯回归对照）** | `--policy.use_vae=false` | 判断原版 CVAE 在单目标任务上是否原本就处于坍缩状态 |

### 4.2 重点观测指标（如何判断改动是否有效）

1. **训练曲线（wandb）**：对比 Baseline vs Exp A 的 `kld_loss` 与 `l1_loss`：
   - 关注 Exp A 的 `kld_loss` 是否稳定在一个健康非零区间（既不塌缩到 ~0，也不过大导致 `l1_loss` 欠拟合）；
   - 关注验证集/开环评估的平移与旋转误差（注意：在纯单峰样本上，两者平均误差可能接近；真正拉开差距的应是**多草莓/多峰场景**）。
2. **多峰探测（推荐快速诊断）**：固定同一张含多颗草莓或模糊场景的验证图像，在推理时不再强制 $z=\mathbf{0}$，而是采样多组 $z \sim \mathcal{N}(0, I)$ 投影轨迹到图像上观察：
   - 健康的 CVAE 应随 $z$ 变化输出**多条物理合理的备选轨迹**（如分别指向不同草莓或不同切入角度/快慢），而非完全重合（坍缩）或随机乱飘（后验未对齐视觉）。

### 4.3 本地验证与一键回退

- **单元测试**（`tests/policies/test_act_umi_enhancements.py`）：
  ```bash
  pytest -v tests/policies/test_act_umi_enhancements.py tests/processor/test_act_processor.py
  ```
- **如需单独回退 CVAE 视觉条件改动（保留 `c224cc62` 统计量与默认配置修复）**：
  ```bash
  git revert 665e1d6d
  ```
