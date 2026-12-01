# DinoFlow (`dino_flow`)

Lightweight visuomotor policy pairing a **DINOv3-S** (`vit_small_patch16_dinov3`, ~21.6M params) visual backbone with a 6-layer **AdaLN-Zero Diffusion Transformer (DiT)** flow-matching action head (~67M parameters total at `dim_model=512`).

## Architecture

1. **Vision Backbone (`DinoV3Backbone`)**: Extracts spatial patch tokens (e.g., $15 \times 20$ at `image_size=(240, 320)`) and `[CLS]` tokens per camera without pooling away spatial coordinates.
2. **Observation Encoder**: Adds 2D sinusoidal positional embeddings and learned camera embeddings, optionally modulates patch tokens via zero-initialized proprioceptive FiLM (`use_film=True`), appends the `[CLS]` and proprioceptive state tokens, and refines them through a 2-layer pre-norm Transformer encoder.
3. **Flow-Matching DiT Head**: Predicts velocity $v_\theta(x_t, t \mid \text{obs})$ along the linear flow path $x_t = t \cdot \epsilon + (1 - t) \cdot a$ ($t \in [0, 1]$, target $\epsilon - a$). Observations are encoded **once** per inference call and reused across all Euler ODE integration steps (`num_inference_steps=10`).

## Key Knobs

- `--policy.vision_backbone=vit_small_patch16_dinov3`
- `--policy.image_size=[240,320]` (must be divisible by patch size 16)
- `--policy.freeze_vision_backbone=false` (default low-LR fine-tuning via `--policy.optimizer_lr_backbone=1e-5`)
- `--policy.image_crop_ratio=1.0` (set `< 1.0`, e.g. `0.95`, for random-crop augmentation during training)
- `--policy.num_inference_steps=10` (Euler ODE steps at inference; 4–10 steps typical)
- `--policy.chunk_size=30 --policy.n_action_steps=15`
- `--policy.use_umi_relative_ee=true` (with `--dataset.use_imagenet_stats=true`)

## Installation

Install the optional `dinov3` extra (`timm>=1.0.20,<1.1.0`):

```bash
uv sync --extra dinov3
```
