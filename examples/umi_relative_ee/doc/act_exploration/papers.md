# 相关文献：链接、摘要与对应关系

> 整理日期：2026-12-05。仓库不存论文 PDF（仓库公开，且 PDF 会永久增大体积），这里只放 arXiv 链接和摘要。
> 摘要来自阅读原文；标"未读"的只有来源信息。

---

## 1. 直接相关：ACT 的 CVAE 到底有没有用

### ACT 原文

- *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware*，Zhao, Kumar, Levine, Finn，RSS 2023。https://arxiv.org/abs/2304.13705
- 被检验的说法：Fig. 8(c) 人类演示数据下带 CVAE 35.3%、不带 2%；z 是"风格变量"；时序集成 +3.3%；chunk size k=1 约 1%。
- 阅读笔记见 `notes/01_ACT_论文核心解析与源码对照.md`。

### Kang，*The Latent That Never Was: A Forensic Re-run of the CVAE Ablation in Action Chunking Transformers*

- Bo Kang（根特大学），2026-09，arXiv:2609.16745。https://arxiv.org/abs/2609.16745
- 代码与结果：`aida-ugent/act-cvae-forensics`，另有精简实现 `bokang-ugent/nanoACT`。
- **复现**：论文的 35% → 2% 没有重现。
  - 原版代码、1 万步（README 预算）、3 个种子、按验证损失选 checkpoint 并用时序集成、128 个初始位姿：两任务平均带编码器 26.0%、不带 45.2%；方块递送 35.9% 对 72.4%。
  - 10 万步、最终 checkpoint、整段执行、512 个位姿：方块递送 原版 78.8% 对 74.5%，他自己的实现 74.4% 对 74.2%，LeRobot 78.6% 对 78.8%；插入 17.1% 对 16.9%。差值都小于种子间标准差。
  - 用原始图像重做（10 对种子，1 万步）：+3.3 个点，95% 区间 [−7.0, +13.6]；10 万步 3 个种子 +3.9，[−3.7, +11.5]。方向不确定。
  - 脚本演示数据：无一致优势。
- **可能的解释**：没有一个能复现 2%，原因未知，需要原作者的记录。
  - 训练长度：差距变号。
  - checkpoint 选择：带编码器时验证损失含 KL 项，两边的选择标准不同。1 万步时按验证损失选，带编码器的成功率掉 20 个点，不带的只掉 2 个点。
  - 执行方式：时序集成让不带编码器的均值提高 15.6 个点。
  - 物理引擎版本影响很小；LeRobot 的图像转换会改变估计。
- **latent 探针**：
  - kl 权重 10 及 0.001–10 的扫描：全部没有活跃维度，采样 z 相对 z=0 的重建收益约 0。0.001 时 KL 只有 0.0021 nats。
  - 噪声对照：训练时把编码器输出换成标准正态噪声，成功率相近（74.0% 对 74.4% 对 74.2%）。
  - 正对照：PushT 在 kl 权重 0.01 时有 2 个活跃维度，重建收益 +14.4%；方块递送在权重 0 时 +84%。
  - 内容探针（权重 0 的模型）：整条演示层面的时间、速度、平滑度、路径长度，R² 最高 +0.002；chunk 层面的运动 R² 0.61。携带的是动作运动，不是风格。
  - 埋点选择实验：脚本演示里用抛硬币决定高或低交接，选择一开始对解码器不可见。权重 0.001–10 没有活跃维度，分类器能从均值读出选择 57%–73%；权重 0 时 100%，重建收益 +72%。
  - **给编码器输入图像特征**（池化后的解码器视觉特征，阻断梯度到图像主干）：重建收益仍在 ±0.24% 内。这对应本仓库 `vae_encoder_use_vision` 的做法。
  - free bits：最多激活 32 个维度，但重建收益仍约 0。
  - 极小权重（1e-5）有重建收益，但成功率低于不带编码器的基线。
- **建议**：去掉编码器降低训练成本（原版参数 83.9M → 66.5M），对成功率的影响仍不确定。关于一个组件是否有效的结论，应写明训练和评估设置，并在考虑训练种子间差异的独立重跑中检验。
- **文中提到的事实**：ACT 一作在 GitHub issue 里写过 CVAE "might not matter much"；调参指南建议高 KL 权重或去掉编码器；ALOHA Unleashed、Mobile ALOHA、HumanPlus 的发布代码省略编码器或设为可选。
- **与本项目的关系**：与台式机的独立结果一致（见 `desktop_log.md`）。他补上了"原版代码"这一环，也测过"只给编码器加视觉"。

### Mazza 等，*Understanding multimodal failure in action-chunking behavioral cloning*（未读）

- arXiv:2605.22493，2026。https://arxiv.org/abs/2605.22493
- 据 Kang 的转述：推导了保留不同行为所需的 KL 权重阈值；无 latent 的策略在标准基准上优于固定先验的 CVAE，在刻意构造的歧义任务上顺序反转。
- 与"z 什么时候才有用"这个问题最接近，建议下一步阅读。

## 2. 设计参考：让 z 只编码条件决定不了的部分

### Lynch 等，*Learning Latent Plans from Play*

- Lynch, Khansari, Xiao, Kumar, Tompson, Levine, Sermanet（Google Brain），CoRL 2019。https://arxiv.org/abs/1903.01973 ，项目页 https://learning-from-play.github.io
- **问题**：从无标签的遥操作 play 数据学习目标条件策略。同一对（当前状态，目标状态）之间有多种可行的高层行为，动作分布多峰。
- **结构（Play-LMP）**：序列到序列的 CVAE。
  - 识别编码器：双向 RNN，看整段窗口的图像序列和本体状态，输出 q(z | τ)。
  - 提议编码器：前馈网络，只看当前状态和目标状态，输出 p(z | s_c, s_g)，是学出来的条件先验。
  - 解码器：RNN 策略，输入当前状态、目标和 z。
- **损失**：动作重建的最大似然，加 β·KL(q(z | τ) ‖ p(z | s_c, s_g))。KL 加在两个编码器之间，不是对固定的标准正态。文中说 β < 1 就足以避免后验坍缩，正文没有给出具体数值。
- **测试时**：由提议编码器得到分布，采一个 z，闭环解码，每 32 步（1 Hz）重新推断。
- **结果**：18 个任务。

  | 方法 | 像素输入 | 状态输入 |
  |---|---|---|
  | 每任务单独训练的 BC | 66.5% | 70.3% |
  | 不带 latent 的目标条件 BC（Play-GCBC） | 58.7% | 77.9% |
  | Play-LMP | 69.4% | 85.5% |

  相对 Play-GCBC 的提升在多峰明显的任务上最大。潜空间按功能聚类。
- **局限（作者自述）**：任务须由单个目标状态描述，不能指定做法（如"慢慢地打开抽屉"）；提议编码器输出为单峰高斯；只在同一环境内验证。
- **与本项目的关系**：后验被拉向"条件已经能预测的部分"，只有条件预测不了的残差才付出 KL 代价。这对应 `notes/04` 中用户所说的"用条件决定确定的部分，用 z 编码随机的部分"。草莓任务没有显式的目标状态，需要改造。

## 3. state 与视觉的关系

这三篇的阅读笔记在 `notes/02_是否真的需要State_深度解读.md`。

- *Do You Need Proprioceptive States in Visuomotor Policies?*，arXiv:2509.18644。带绝对 state 的策略在桌面高度变化时泛化归零；在 state 的高度维加噪声可以恢复。
- *When Would Vision-Proprioception Policies Fail in Robotic Manipulation?*，ICLR 2026，arXiv:2602.12032。
- *Imitation Policies Learn a Proprioceptive Anchor*，arXiv:2611.17658。

## 4. 防止 KL 坍缩的常见工具

以下凭记忆列出，没有逐篇核对：KL 退火与削弱解码器（Bowman et al.，*Generating Sentences from a Continuous Space*，CoNLL 2016）、β-VAE（Higgins et al.，ICLR 2017）、free bits（Kingma et al.，*Improved Variational Inference with Inverse Autoregressive Flow*，NeurIPS 2016）、InfoVAE（Zhao et al.，CVPR 2019）、VampPrior（Tomczak & Welling，AISTATS 2018）、两阶段 VAE（Dai & Wipf，ICLR 2019）。

它们解决的是"让 z 携带信息"。Kang 的 free bits 实验显示：能激活维度，不等于 z 有用；在本项目的语境下，携带的必须是条件决定不了的那部分才有意义。
