# ACT 官方调参指南与工程实践笔记

> **来源整理**：
> - Tony Zhao 官方 [ACT Tuning Tips Google Doc](https://docs.google.com/document/d/1FVIZfoALXg_ZkYKaYVh-qOlaXveq5CtvJHXkY25eYhs/edit?usp=sharing)
> - 官方仓库 [code/act/README.md](https://github.com/tonyzhaozh/act#readme)
> - [HuggingFace LeRobot ACT 官方文档](https://huggingface.co/docs/lerobot/en/act)

---

## 一、Tony Zhao 官方 Tuning Tips（原汁原味要点）

1. **`chunk_size` 是迁移到新环境时最关键的超参数**
   - 经验法则：**一个 chunk 应对应约 1 秒左右的机器人真实运动时长**（例如 50Hz 控制频率下约 50~100 步）。
2. **KL 权重与 CVAE 取舍**
   - 使用较大的 KL 权重（`kl_weight = 10` 或 `100`），或者在演示数据高度一致（如脚本采集、单模态）时甚至可以直接**关闭 CVAE Encoder**（无潜变量，纯 DETR Transformer 回归）。
3. **关于 `temporal_agg`（时间集成）的取舍**
   - 如果推理速度不够导致机械臂动作变慢，或者希望策略更果断：**可以关闭 `temporal_agg`**，并把查询频率（query frequency）调大，甚至等于 `chunk_size`（即每个 chunk 完整开环执行完再重新预测下一个）。作者在真机中尝试过高达 20 的查询间隔。
4. **训练一定要足够久（远远超过 Loss 平台期！）**
   - **核心现象**：即使训练/验证集 L1 loss 早就不再明显下降，继续训练（例如再训 3~4 倍时长），策略的轨迹平滑度、减少卡顿/犹豫以及最终成功率仍会大幅提升。
   - 真机多相机数据建议至少训练 5,000–8,000 epochs（或 LeRobot 下 100k+ steps），并**多测几个不同阶段的 checkpoint**（loss 最低的 checkpoint 不一定是 rollout 成功率最高的）。
5. **Batch Size 与学习率联动**
   - 尽量增大 `batch_size` 并同步提高学习率：例如 `batch_size=8, lr=1e-5` 升级为 `batch_size=64, lr=5e-5`。
6. **多视角独立视觉主干（Separate Backbones）**
   - 注意：原始 `code/act/detr/models/detr_vae.py:121` 中，所有相机默认共享同一个 ResNet-18（`self.backbones[0]`）。作者后续建议改为**每个相机使用独立的 backbone**，可提升多视角特征区分度（尤其是固定视角与腕部视角差异很大时）。
7. **损失函数选择：`L1 Loss > L2 Loss`**
   - L2 损失对精细操作不够精确（微小误差梯度过小，容易模糊定位），实际中 L1 表现明显更好。
8. **动作控制模式：`绝对位置控制 > 增量/速度控制`（域内稳定性视角）**
   - 在域内精细任务中，作者认为绝对位置控制比增量/速度控制更容易纠偏恢复（注意与 `2509.18644` 在**跨高度泛化**场景下偏好相对末端位姿的结论对比思考！）。

---

## 二、官方仿真基准参考指标（`code/act/`）

在官方 `tonyzhaozh/act` 的默认训练命令下：

```bash
python3 imitate_episodes.py \
  --task_name sim_transfer_cube_scripted \
  --ckpt_dir <ckpt_dir> \
  --policy_class ACT \
  --kl_weight 10 \
  --chunk_size 100 \
  --hidden_dim 512 \
  --batch_size 8 \
  --dim_feedforward 3200 \
  --num_epochs 2000 \
  --lr 1e-5 \
  --seed 0
```

- `sim_transfer_cube_scripted` 预期成功率：**~90%**
- `sim_insertion_scripted` 预期成功率：**~50%**

---

## 三、LeRobot 框架下的关键参数映射

若使用 HuggingFace LeRobot 直接加载本目录 `datasets/` 下的 v3.0 数据集训练 ACT：

| 参数 | 含义 | 注意事项 |
| :--- | :--- | :--- |
| `--policy.type=act` | 选用 ACT 策略 | 参数量约 80M（原版 ResNet18 + Transformer），单卡数小时可收敛 |
| `--policy.chunk_size=100` | 单次预测的未来步数 $k$ | 决定模型预测视野 |
| `--policy.n_action_steps` | 每次推理实际执行的步数 | **若开启时间集成，必须设为 `1`** |
| `--policy.temporal_ensemble_coeff=0.01` | 时间集成衰减系数 $m$ | 关闭时可设更大的 `n_action_steps` 提升推理帧率 |
