# DINOv3-S Visuomotor Policies (`act` + DINOv3 and `dino_flow`)

## 1. Goal & Motivation

For fixed, short-horizon (~10 s) single-task manipulation such as strawberry picking in the UMI relative-EE setup, multi-billion-parameter Vision-Language-Action (VLA) models like $\pi_{0.5}$ carry substantial training and inference overhead for open-world semantic generalization and language conditioning that a single-task policy does not need. Conversely, vanilla ACT with a ResNet-18 backbone and CVAE head can struggle on fine spatial boundary localization (berries, stems, occluding leaves) and can average across multi-modal approach trajectories.

This work implements two lightweight (<100M parameter) visuomotor policy variants built on a shared **DINOv3-S** self-supervised Vision Transformer backbone:

- **Variant A (`act` with `vit_small_patch16_dinov3`)**: Fast baseline keeping ACT's Transformer encoder/decoder, UMI relative-EE processors, and CVAE/L1 (or flow/diffusion) objectives while swapping ResNet-18 for DINOv3-S spatial patch tokens.
- **Variant B (`dino_flow`)**: Recommended default pairing DINOv3-S spatial patch + `[CLS]` tokens, proprioceptive FiLM conditioning, and a 2-layer observation encoder with a 6-layer AdaLN-Zero Diffusion Transformer (DiT) flow-matching action head.

## 2. Design Decisions

### Shared Vision Backbone (`DinoV3Backbone`)
- **Model**: `timm` `vit_small_patch16_dinov3` (`timm/vit_small_patch16_dinov3.lvd1689m`, ~21.6M parameters, non-gated Hub checkpoint).
- **Token geometry**: Hidden width `384`, patch size `16`, `5` prefix tokens (`1` `[CLS]` + `4` register tokens), and RoPE positional encoding so arbitrary `(H, W)` multiples of `16` are supported without weight interpolation hacks.
- **Input normalization & resolution**:
  - Expects ImageNet mean/std normalization, matching LeRobot's pipeline with `--dataset.use_imagenet_stats=true` and `VISUAL: MEAN_STD`.
  - Default input size is `(240, 320)`, preserving the `480x640` camera aspect ratio via `F.interpolate(..., mode="bilinear", antialias=True, align_corners=False)` and yielding a `15x20` (`300`-token) spatial grid per camera — matching ResNet-18's token count.
- **Optional random crop & freezing**: Supports `crop_ratio` in `(0, 1]` during training and `freeze=True` (sets `requires_grad_(False)` and keeps the ViT in `eval()` even when `.train()` is called).
- **Dependency isolation**: Added optional extra `dinov3 = ["timm>=1.0.20,<1.1.0"]` in `pyproject.toml` (also included in `all`). `timm` is imported lazily inside `DinoV3Backbone.__init__` behind `require_package("timm", extra="dinov3")`, so base installs and unrelated policies remain unaffected. Every command using DINOv3 must run with `uv run --extra dinov3 ...`.

### Variant A: `act` + DINOv3-S
- Integrated as a `vision_backbone` option (`"vit_small_patch16_dinov3"` or any `"dinov3"` timm name) on the existing `act` policy rather than creating a separate ACT fork.
- **Rationale**: Preserves ACT's existing UMI relative-EE processors, evaluation/deployment scripts, `get_optim_params` (`optimizer_lr_backbone` via the `model.backbone` prefix), and `l1` / `flow_matching` / `diffusion` objectives.
- `DinoV3Backbone.forward` returns `{"feature_map": (B, C, h, w), "cls_token": (B, C)}`, plugging directly into ACT's `Conv2d(..., kernel_size=1)` projection and `ACTSinusoidalPositionEmbedding2d`.
- Guardrail: `consecutive_frames > 1` raises `ValueError` when using DINOv3 because frame stacking widens ResNet `conv1`.

### Variant B: `dino_flow`
- **Observation encoder**:
  - Per camera: extracts spatial patch tokens `(B, h*w, 384)` and `[CLS]` token `(B, 384)` using the shared `DinoV3Backbone`.
  - Projects patches (`Linear(384 -> dim_model)`), optionally modulates them with zero-initialized proprioceptive FiLM (`use_film=True`: `tok * (1 + gamma) + beta`), adds `ACTSinusoidalPositionEmbedding2d` and learned camera embeddings `cam_embed`, and appends projected `[CLS]` (`use_cls_token=True`) and proprioceptive state tokens.
  - Passes the token sequence through a `2`-layer pre-norm `nn.TransformerEncoder` (GELU) + `LayerNorm` to form `memory`, and projects `memory.mean(dim=1)` to a global conditioning vector `cond`.
- **Flow-matching DiT head**:
  - `6`-layer `DiTBlock` using AdaLN-Zero (`SiLU -> Linear(D, 9D)`, zero-initialized) conditioning on `time_mlp(ACTFlowTimeEmbedding(t)) + cond`.
  - Each block runs action chunk self-attention, cross-attention to `memory`, and a GELU MLP (`dim_feedforward=2048`), followed by a zero-initialized final AdaLN + `Linear(D, action_dim)` so initial predicted velocity is identically `0`.
- **Flow matching convention & inference caching**:
  - Matches the repository's convention: `x_t = t * noise + (1 - t) * actions`, target velocity `noise - actions`, `Beta(1.5, 1.0) * 0.999 + 0.001` time sampling, and Euler ODE integration from `t = 1 -> 0` via `integrate_flow_matching` (`num_inference_steps=10` default).
  - Observations (`memory, cond`) are encoded **once** per inference call and reused across all ODE steps.
- **Defaults & optimization**: `chunk_size=30`, `n_action_steps=15`, `dim_model=512`, `n_heads=8`, AdamW (`lr=1e-4` head, `optimizer_lr_backbone=1e-5`), and `CosineDecayWithWarmupSchedulerConfig` (`1000` warmup steps, `100_000` decay steps, `decay_lr=1e-6`).

### New Configuration Fields

| Policy | Field | Default | Purpose |
| :--- | :--- | :--- | :--- |
| `act` | `vision_backbone` | `"resnet18"` | Accepts `"resnet*"` or `"*dinov3*"` |
| `act` | `dinov3_pretrained` | `True` | Load pretrained timm weights for DINOv3 |
| `act` | `dinov3_image_size` | `(240, 320)` | Target `(H, W)` passed to DINOv3 |
| `act` | `dinov3_crop_ratio` | `1.0` | Random crop ratio `< 1.0` during training |
| `act` | `freeze_vision_backbone` | `False` | Freeze vision backbone and keep in eval mode |
| `dino_flow` | `vision_backbone` | `"vit_small_patch16_dinov3"` | timm DINOv3 backbone identifier |
| `dino_flow` | `vision_backbone_pretrained` | `True` | Load pretrained timm weights |
| `dino_flow` | `image_size` | `(240, 320)` | Target `(H, W)` divisible by patch size 16 |
| `dino_flow` | `image_crop_ratio` | `1.0` | Training random crop ratio in `(0, 1]` |
| `dino_flow` | `freeze_vision_backbone` | `False` | Freeze DINOv3 weights and force eval mode |
| `dino_flow` | `use_cls_token` | `True` | Include `[CLS]` token per camera in `memory` |
| `dino_flow` | `use_film` | `True` | Zero-init proprioceptive FiLM on patch tokens |
| `dino_flow` | `dim_model` / `n_heads` / `dim_feedforward` | `512` / `8` / `2048` | Transformer & DiT width |
| `dino_flow` | `n_obs_encoder_layers` / `n_dit_layers` | `2` / `6` | Observation encoder & DiT depth |
| `dino_flow` | `chunk_size` / `n_action_steps` | `30` / `15` | Prediction horizon & receding execution steps |
| `dino_flow` | `num_inference_steps` | `10` | Euler ODE integration steps at inference |
| `dino_flow` | `optimizer_lr` / `optimizer_lr_backbone` | `1e-4` / `1e-5` | Differential LR for head vs DINOv3 backbone |

## 3. Architecture Diagram (`dino_flow`)

```mermaid
flowchart LR
    IMG["Camera Images (B, 3, H, W)"] --> BACKBONE["DinoV3Backbone (240x320 -> 15x20 patches + CLS)"]
    STATE["Proprio State (B, state_dim)"] --> FILM["Zero-Init FiLM MLP (gamma, beta)"]
    STATE --> STATE_TOK["State Linear + Type Embed"]
    BACKBONE --> PATCH["Patch Linear + 2D SinPos + Cam Embed"]
    FILM --> PATCH
    BACKBONE --> CLS["CLS Linear + Cam Embed"]
    PATCH --> OBS_ENC["2-Layer Obs TransformerEncoder + LN"]
    CLS --> OBS_ENC
    STATE_TOK --> OBS_ENC
    OBS_ENC --> MEMORY["Observation Memory (B, N_tok, D)"]
    OBS_ENC --> POOL["Mean Pool + Linear -> cond"]
    NOISY["Noisy Action Chunk x_t (B, chunk, A)"] --> ACT_IN["Action Linear + Pos Embed"]
    TIME["Flow Time t"] --> TIME_EMB["Sin/Cos Time Embed + MLP"]
    TIME_EMB --> COND_SUM["c = time_emb + cond"]
    POOL --> COND_SUM
    ACT_IN --> DIT["6x AdaLN-Zero DiTBlock (Self-Attn + Cross-Attn + MLP)"]
    MEMORY --> DIT
    COND_SUM --> DIT
    DIT --> OUT["Final AdaLN + Zero-Init Linear -> v_theta"]
```

## 4. What Was Done

- **Dependencies**: Added `dinov3 = ["timm>=1.0.20,<1.1.0"]` and `"lerobot[dinov3]"` in `all` in [pyproject.toml](file:///home/zfei/code/lerobots/lerobot-fei-v5.0-umi-unified/pyproject.toml), updated [uv.lock](file:///home/zfei/code/lerobots/lerobot-fei-v5.0-umi-unified/uv.lock).
- **Shared Backbone**: Created [dinov3_backbone.py](file:///home/zfei/code/lerobots/lerobot-fei-v5.0-umi-unified/src/lerobot/policies/dinov3_backbone.py) (`DinoV3Backbone`).
- **Variant A (`act` + DINOv3)**: Updated [configuration_act.py](file:///home/zfei/code/lerobots/lerobot-fei-v5.0-umi-unified/src/lerobot/policies/act/configuration_act.py) and [modeling_act.py](file:///home/zfei/code/lerobots/lerobot-fei-v5.0-umi-unified/src/lerobot/policies/act/modeling_act.py).
- **Variant B (`dino_flow`)**: Created:
  - [__init__.py](file:///home/zfei/code/lerobots/lerobot-fei-v5.0-umi-unified/src/lerobot/policies/dino_flow/__init__.py)
  - [configuration_dino_flow.py](file:///home/zfei/code/lerobots/lerobot-fei-v5.0-umi-unified/src/lerobot/policies/dino_flow/configuration_dino_flow.py)
  - [modeling_dino_flow.py](file:///home/zfei/code/lerobots/lerobot-fei-v5.0-umi-unified/src/lerobot/policies/dino_flow/modeling_dino_flow.py)
  - [processor_dino_flow.py](file:///home/zfei/code/lerobots/lerobot-fei-v5.0-umi-unified/src/lerobot/policies/dino_flow/processor_dino_flow.py)
  - [README.md](file:///home/zfei/code/lerobots/lerobot-fei-v5.0-umi-unified/src/lerobot/policies/dino_flow/README.md)
- **Registration & Tooling**: Registered `DinoFlowConfig` / `"dino_flow"` in [__init__.py](file:///home/zfei/code/lerobots/lerobot-fei-v5.0-umi-unified/src/lerobot/policies/__init__.py), [factory.py](file:///home/zfei/code/lerobots/lerobot-fei-v5.0-umi-unified/src/lerobot/policies/factory.py), [datasets/factory.py](file:///home/zfei/code/lerobots/lerobot-fei-v5.0-umi-unified/src/lerobot/datasets/factory.py), and `inference_step_field` in [eval_open_loop_dataset.py](file:///home/zfei/code/lerobots/lerobot-fei-v5.0-umi-unified/examples/umi_relative_ee/eval_open_loop_dataset.py).
- **Unit Tests**: Added [test_dinov3_policies.py](file:///home/zfei/code/lerobots/lerobot-fei-v5.0-umi-unified/tests/policies/test_dinov3_policies.py) and ran:
  - `PYTHONPATH=src uv run --extra dinov3 --extra diffusion --extra test pytest tests/policies/test_dinov3_policies.py tests/policies/test_act_flow_matching.py tests/policies/test_act_umi_state_window.py tests/policies/test_act_consecutive_frames.py tests/policies/test_flow_matching.py -q` -> **73 passed** (`--extra diffusion` is required for the ACT diffusion objective tests in `test_act_flow_matching.py`).
  - `PYTHONPATH=src uv run --extra dinov3 --extra test pytest tests/policies/test_policies.py -q -k act` -> **6 passed, 7 skipped**.
  - **Environment gotcha**: The shell's inherited ROS `PYTHONPATH` (`/opt/ros/kilted/...`) loads `launch_testing` into pytest and fails on a missing `lark` dependency; running with `PYTHONPATH=src` avoids this.

## 5. Status Checklist

- [x] Format modified files with `ruff format` and verify `ruff check` + unit tests stay green
- [x] Run 300-step real-data smoke training on RTX 4090 for Variant A (`act_dinov3_vae`) and Variant B (`dino_flow`)
- [x] Run open-loop evaluation (2 validation episodes) for both smoke checkpoints to measure inference latency
- [x] Add launch scripts ([run_act_dinov3.sh](file:///home/zfei/code/lerobots/lerobot-fei-v5.0-umi-unified/examples/umi_relative_ee/dinov3/run_act_dinov3.sh), [run_dino_flow.sh](file:///home/zfei/code/lerobots/lerobot-fei-v5.0-umi-unified/examples/umi_relative_ee/dinov3/run_dino_flow.sh)) and [README.md](file:///home/zfei/code/lerobots/lerobot-fei-v5.0-umi-unified/examples/umi_relative_ee/dinov3/README.md) under `examples/umi_relative_ee/dinov3/`

## 6. Results (Measured on RTX 4090)

| Variant | Total Params | Trainable Params | Train Speed (300-step avg) | Smoke Loss (step 50 -> 300) | Open-Loop Latency (19 warm samples) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Variant A (`act` + DINOv3-S VAE) | 61,934,282 | 61,934,282 | 20.65 step/s | 11.273 -> 2.456 | mean 9.88 ms / median 9.52 ms / p95 12.64 ms (274.1 MB peak) |
| Variant B (`dino_flow` DiT, 10 ODE steps) | 69,563,402 | 69,563,402 | 22.14 step/s | 0.579 -> 0.090 | mean 23.91 ms / median 23.35 ms / p95 30.92 ms (305.6 MB peak) |

## 7. Known Gaps & Suggested Ablations

- **Known gaps**:
  - No EMA weights for `dino_flow`.
  - No RTC (`RTC_POLICIES`) hook wired for `dino_flow` yet.
  - No 1D-UNet action head variant implemented (DiT only).
  - Using `act` with `action_objective=flow_matching` re-runs the DINOv3 backbone on every ODE step (unlike `dino_flow`, which caches `memory, cond`).
- **Suggested ablations**:
  - `freeze_vision_backbone=true` vs. low-LR fine-tuning (`optimizer_lr_backbone=1e-5` / `1e-6`).
  - Random crop augmentation (`dinov3_crop_ratio=0.95` / `image_crop_ratio=0.95`).
  - Inference ODE step count sweep (`4`, `8`, `10` steps via `eval_open_loop_dataset.py --num_steps`).
  - Variant A with `--policy.action_objective=flow_matching --policy.use_vae=false`.

## 8. How to Run

### Full Training Scripts

```bash
# Variant A (ACT + DINOv3-S, 100k steps, seed 1000)
./examples/umi_relative_ee/dinov3/run_act_dinov3.sh 100000 1000 10000

# Variant B (DinoFlow, 100k steps, seed 1000)
./examples/umi_relative_ee/dinov3/run_dino_flow.sh 100000 1000 10000
```

### Smoke Training (300 steps, UMI relative-EE strawberry dataset)

```bash
# Variant A: ACT + DINOv3-S (VAE)
HF_HUB_OFFLINE=0 PYTHONPATH=src uv run --extra training --extra dinov3 python examples/umi_relative_ee/train_umi_relative_ee.py \
  --dataset.repo_id=sroi/sroiv2_strawberry_picking_lab_1459_occlusion \
  --dataset.root=/mnt/data1/sroi/lerobot/sroiv2_strawberry_picking_lab_1459_occlusion \
  --dataset.use_imagenet_stats=true --dataset.video_backend=pyav --policy.device=cuda \
  --policy.use_umi_relative_ee=true --policy.umi_rot6d_identity_norm=true --policy.push_to_hub=false \
  --steps=300 --batch_size=8 --num_workers=4 --log_freq=50 --eval_freq=0 \
  --save_checkpoint=true --save_freq=300 --wandb.enable=false \
  --output_dir=outputs/dinov3_smoke/act_dinov3_vae --job_name=act_dinov3_vae \
  --policy.type=act --policy.chunk_size=30 --policy.n_action_steps=30 \
  --policy.vision_backbone=vit_small_patch16_dinov3 --policy.dinov3_image_size=[240,320] \
  --policy.use_vae=true --policy.optimizer_lr=1e-5 --policy.optimizer_lr_backbone=1e-6

# Variant B: DinoFlow (DINOv3-S + DiT Flow Matching)
HF_HUB_OFFLINE=0 PYTHONPATH=src uv run --extra training --extra dinov3 python examples/umi_relative_ee/train_umi_relative_ee.py \
  --dataset.repo_id=sroi/sroiv2_strawberry_picking_lab_1459_occlusion \
  --dataset.root=/mnt/data1/sroi/lerobot/sroiv2_strawberry_picking_lab_1459_occlusion \
  --dataset.use_imagenet_stats=true --dataset.video_backend=pyav --policy.device=cuda \
  --policy.use_umi_relative_ee=true --policy.umi_rot6d_identity_norm=true --policy.push_to_hub=false \
  --steps=300 --batch_size=8 --num_workers=4 --log_freq=50 --eval_freq=0 \
  --save_checkpoint=true --save_freq=300 --wandb.enable=false \
  --output_dir=outputs/dinov3_smoke/dino_flow --job_name=dino_flow \
  --policy.type=dino_flow --policy.chunk_size=30 --policy.n_action_steps=15 \
  --policy.image_size=[240,320]
```

### Open-Loop Validation Eval

```bash
PYTHONPATH=src uv run --extra training --extra dinov3 python examples/umi_relative_ee/eval_open_loop_dataset.py \
  --pretrained_path=outputs/dinov3_smoke/dino_flow/checkpoints/last/pretrained_model \
  --dataset_root=/mnt/data1/sroi/lerobot/sroiv2_strawberry_picking_lab_validation \
  --repo_id=sroi/sroiv2_strawberry_picking_lab_validation \
  --episode_indices 0 1 --output_dir=outputs/dinov3_smoke/eval_dino_flow
```
