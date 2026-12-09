# DinoFlow vs. Vanilla Diffusion Policy — Matched Smoke Comparison

Date: 2026-12-09 · Hardware: RTX 4090 · Dataset: `sroi/sroiv2_strawberry_picking_lab_1459_occlusion`

## 1. Goal

Head-to-head comparison of the recommended DINOv3 policy variant **DinoFlow** (`dino_flow`, see
[dinov3_policies.md](./dinov3_policies.md)) against **vanilla Diffusion Policy** (`diffusion`,
Columbia DP port in `src/lerobot/policies/diffusion/`) on the UMI relative-EE strawberry-picking
task, under a matched training budget and identical evaluation metrics.

## 2. Setup (identical for both)

- **Data**: `sroiv2_strawberry_picking_lab_1459_occlusion` (1459 episodes, 141K frames), UMI
  relative-EE pipeline: raw 7D absolute actions → 10D relative rot6d actions, derived 20D state
  (window W=2), `umi_rot6d_identity_norm=true`.
- **Budget**: 300 training steps, batch size 8 (~0.02 epoch — step count is the matched unit).
- **Action horizon**: predict 30 (`chunk_size=30`), execute 15 (`n_action_steps=15`).
  DP required `horizon=32` because its UNet downsamples by `2^len(down_dims)=8`.
- **Eval**: `examples/umi_relative_ee/eval_open_loop_dataset.py` on validation episodes 0 and 1 of
  `sroiv2_strawberry_picking_lab_validation`, 10 samples per episode, same metrics JSON.
- **DP config**: fully vanilla defaults — ResNet-18 (`ResNet18_Weights.IMAGENET1K_V1`) +
  SpatialSoftmax (32 keypoints), separate encoder per camera, UNet `down_dims=(512,1024,2048)`,
  DDPM `num_train_timesteps=100`, ε-prediction, `n_obs_steps=1` (required by UMI mode),
  full-resolution 480×640 images.
- **DinoFlow config**: defaults — DINOv3-S backbone at 240×320, FiLM + 2-layer obs encoder,
  6-layer AdaLN-Zero DiT, flow matching, 10 Euler ODE steps at inference.

## 3. Training Results

| | Vanilla DP | DinoFlow |
| :--- | :--- | :--- |
| Params (all trainable) | 261.4M | 69.6M |
| Train speed (300-step avg) | ~14 step/s | 22.1 step/s |
| Loss @ step 50 → 300 | 1.043 → 0.142 | 0.579 → 0.090 |

Losses are **not** directly comparable across policies: DP minimizes DDPM ε-prediction MSE while
DinoFlow minimizes flow-matching velocity MSE — different targets and scaling.

## 4. Open-Loop Eval Results (episode-balanced means)

| Metric | Vanilla DP (100 DDPM steps) | DinoFlow (10 ODE steps) | Better |
| :--- | :--- | :--- | :--- |
| rotation chunk RMSE (deg) | 44.34 | **6.76** | DinoFlow, ~6.6× |
| rotvec MSE per dim (deg²) | 690.2 | **17.9** | DinoFlow, ~39× |
| XYZ chunk RMSE (m) | 0.1035 | **0.0441** | DinoFlow, ~2.3× |
| XYZ end error (m) | 0.1132 | **0.0532** | DinoFlow |
| gripper chunk RMSE | **0.279** | 0.308 | DP, slightly |
| action acc @0.5τ | 0.231 | **0.391** | DinoFlow |
| action acc @0.1τ | 0.072 | **0.098** | DinoFlow |
| rotvec acc @0.5τ | 0.036 | **0.209** | DinoFlow |
| XYZ acc @0.5τ | 0.296 | **0.526** | DinoFlow |
| rot jerk (deg/step², GT ≈ 0.12) | 39.4 | **8.2** | DinoFlow |
| XYZ jerk (m/step², GT ≈ 0.0005) | 0.150 | **0.039** | DinoFlow |
| Inference latency (mean / median / p95) | 466 / 469 / 487 ms | **23.9 / 23.3 / 30.9 ms** | DinoFlow, ~20× |
| Peak CUDA memory | 1152 MB | **306 MB** | DinoFlow |

Artifacts:

- DP checkpoint: `outputs/dinov3_smoke/diffusion/checkpoints/000300/pretrained_model`
- DP metrics: `outputs/dinov3_smoke/eval_diffusion/diffusion_000300_open_loop_metrics.json`
- DinoFlow checkpoint: `outputs/dinov3_smoke/dino_flow/checkpoints/000300/pretrained_model`
- DinoFlow metrics: `outputs/dinov3_smoke/eval_dino_flow/dino_flow_000300_open_loop_metrics.json`

## 5. Takeaways

- DinoFlow wins on essentially every metric at this budget, most dramatically on **rotation**
  (44° vs 6.8° chunk RMSE) and **latency** (~20× faster). The latency gap comes from the head,
  not the backbone: DinoFlow reuses cached observation `memory`/`cond` across 10 cheap DiT Euler
  steps, while DP re-runs its 2048-dim UNet for all 100 DDPM steps.
- The rotation gap is consistent with the design hypothesis in
  [dinov3_policies.md](./dinov3_policies.md): SpatialSoftmax pooling collapses spatial layout
  early, while DinoFlow's DiT cross-attends to the full 15×20 patch grid per camera — important
  for rot6d orientation targets.
- DP's only win is gripper chunk RMSE (0.279 vs 0.308), suggesting the gap may narrow at full
  training budget.

## 6. Caveats

- **Smoke scale only**: 300 steps, 2 validation episodes, 20 samples. Not a converged-model
  comparison.
- DP is handicapped two ways here: it trains at full 480×640 resolution (DinoFlow downsamples to
  240×320 internally), and its cosine schedule (500 warmup steps) has only reached lr ≈ 5.5e-5
  by step 300.
- DP inference used the vanilla default of 100 DDPM steps; DDIM with fewer steps would close some
  of the latency gap at a quality cost (not measured here).

## 7. Reproduction

```bash
# Train vanilla DP (300-step smoke)
HF_HUB_OFFLINE=0 PYTHONPATH=src uv run --extra training python examples/umi_relative_ee/train_umi_relative_ee.py \
  --dataset.repo_id=sroi/sroiv2_strawberry_picking_lab_1459_occlusion \
  --dataset.root=/mnt/data1/sroi/lerobot/sroiv2_strawberry_picking_lab_1459_occlusion \
  --dataset.use_imagenet_stats=true --dataset.video_backend=pyav --policy.device=cuda \
  --policy.use_umi_relative_ee=true --policy.umi_rot6d_identity_norm=true --policy.push_to_hub=false \
  --steps=300 --batch_size=8 --num_workers=4 --log_freq=50 --eval_freq=0 \
  --save_checkpoint=true --save_freq=300 --wandb.enable=false \
  --output_dir=outputs/dinov3_smoke/diffusion --job_name=diffusion_dp \
  --policy.type=diffusion --policy.n_obs_steps=1 --policy.horizon=32 --policy.chunk_size=30 --policy.n_action_steps=15

# Open-loop eval (same command for either checkpoint)
PYTHONPATH=src uv run --extra training python examples/umi_relative_ee/eval_open_loop_dataset.py \
  --pretrained_path=outputs/dinov3_smoke/diffusion/checkpoints/last/pretrained_model \
  --dataset_root=/mnt/data1/sroi/lerobot/sroiv2_strawberry_picking_lab_validation \
  --repo_id=sroi/sroiv2_strawberry_picking_lab_validation \
  --episode_indices 0 1 --output_dir=outputs/dinov3_smoke/eval_diffusion
```

## 8. Next Steps

- Matched **100k-step** runs for both policies (DP: same command with `--steps=100000`;
  DinoFlow: `./examples/umi_relative_ee/dinov3/run_dino_flow.sh 100000 1000 10000`).
- DP with `noise_scheduler_type=DDIM` and a `--num_steps` sweep (e.g. 10/16/32) at eval time for a
  latency-matched comparison.
- Widen the eval to more validation episodes for tighter confidence intervals.
