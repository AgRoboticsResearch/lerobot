# DINOv3-S Policies for UMI Relative-EE Strawberry Picking

Two lightweight (<70M parameter) visuomotor policy variants pairing a **DINOv3-S** (`vit_small_patch16_dinov3`) spatial patch backbone with compact action heads for single-task, short-horizon manipulation:

- **Variant A (`act` + `vit_small_patch16_dinov3`)**: Fast CVAE/L1 (or flow/diffusion) baseline reusing ACT's Transformer encoder-decoder and UMI processors.
- **Variant B (`dino_flow`)**: Recommended default pairing DINOv3-S spatial patch + `[CLS]` tokens, zero-init proprioceptive FiLM, and a 2-layer observation encoder with a 6-layer AdaLN-Zero DiT flow-matching head. Observations are encoded once per inference chunk and reused across Euler ODE steps.

## Measured Smoke Specs (RTX 4090, 240x320 input -> 15x20 patch grid)

| Variant | Total Params | Trainable Params | Train Speed | Open-Loop Mean Latency | Peak CUDA Mem |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Variant A (`act` + DINOv3-S VAE) | 61,934,282 | 61,934,282 | 20.65 step/s (300-step avg) | 9.88 ms (median 9.52 ms) | 274.1 MB |
| Variant B (`dino_flow`, 10 ODE steps) | 69,563,402 | 69,563,402 | 22.14 step/s (300-step avg) | 23.91 ms (median 23.35 ms) | 305.6 MB |

## Requirements

- Always pass `--dataset.use_imagenet_stats=true` (and `--validation_dataset.use_imagenet_stats=true`) so images arrive ImageNet-normalized for DINOv3-S.
- Run via `uv run --extra training --extra dinov3 ...` so `timm` (`dinov3` extra) and `accelerate`/`datasets` (`training` extra) are active.

## Launch Commands

```bash
# Variant A (100k steps, seed 1000, save every 10k)
./examples/umi_relative_ee/dinov3/run_act_dinov3.sh 100000 1000 10000

# Variant B (100k steps, seed 1000, save every 10k)
./examples/umi_relative_ee/dinov3/run_dino_flow.sh 100000 1000 10000

# Resume an interrupted run
UMI_RESUME=true ./examples/umi_relative_ee/dinov3/run_dino_flow.sh 100000 1000 10000
```

Environment overrides: `DINO_ROOT`, `UMI_TRAIN_ROOT`, `UMI_VAL_ROOT`, `BATCH_SIZE`, `FREEZE`, `LR_BACKBONE`, `VAL_FREQ`.

## CoRP for UMI strawberry picking

`--policy.type=corp` adapts the [CoRP paper](https://arxiv.org/abs/2610.08183) and [reference implementation](https://github.com/corp-policy/CoRP/tree/52445740aa9517ae396cc8fb14bae8fe5922f118). It uses the same DINOv3-S backbone, UMI relative-EE transforms, optimizer schedule, and held-out split as DinoFlow. CoRP compresses each camera's patch grid to 48 learned-query tokens and uses a single DiT block that caches the observation keys and values for all 10 Euler steps. A learned task token conditions the resampler and DiT for the single strawberry-picking task, with a separate token for UMI proprioception. Start training with the pretrained DINOv3 backbone and a freshly initialized CoRP head.

```bash
export DINO_ROOT="$PWD/outputs/dinov3_training"
DINO_POLICY=corp ./examples/umi_relative_ee/dinov3/run_dino_flow.sh 100000 1000 10000
```

Set `UMI_RESUME=true` with the same `DINO_POLICY`, `DINO_ROOT`, seed, and step count to resume from the last checkpoint. For a CPU smoke run, use `DINO_DEVICE=cpu`, `BATCH_SIZE=1`, `NUM_WORKERS=0`, and `VAL_FREQ=0` with a short step budget.

```bash
PYTHONPATH=src uv run --extra training --extra dinov3 python \
  examples/umi_relative_ee/eval_open_loop_dataset.py \
  --pretrained_path="$DINO_ROOT/train/corp_seed1000_100000steps/checkpoints/last/pretrained_model" \
  --dataset_root=/mnt/data1/sroi/lerobot/sroiv2_strawberry_picking_lab_validation \
  --repo_id=sroi/sroiv2_strawberry_picking_lab_validation \
  --output_dir="$DINO_ROOT/eval/corp_seed1000_100000steps"
```

For a token-budget ablation through `train_umi_relative_ee.py`, vary `--policy.tokens_per_view` while keeping the checkpoint selection and validation split fixed. Sweep `--num_steps` at evaluation time to measure the latency and accuracy tradeoff on one checkpoint.

## Open-Loop Evaluation

```bash
PYTHONPATH=src uv run --extra training --extra dinov3 python \
  examples/umi_relative_ee/eval_open_loop_dataset.py \
  --pretrained_path=/mnt/data1/projects/dinov3_policies/train/dino_flow_seed1000_100000steps/checkpoints/last/pretrained_model \
  --dataset_root=/mnt/data1/sroi/lerobot/sroiv2_strawberry_picking_lab_validation \
  --repo_id=sroi/sroiv2_strawberry_picking_lab_validation
```

## Suggested Ablations

For DINOv3 ACT with fruit instance supervision, see [Fruit Supervision for DINOv3 ACT](../../../docs/dino_act_fruit_segmentation.md) for transfer, joint, and hybrid training commands.

- **Frozen vs. low-LR backbone**: `FREEZE=true ./examples/umi_relative_ee/dinov3/run_dino_flow.sh` vs. `LR_BACKBONE=1e-5` (default).
- **Random crop augmentation**: Pass `--policy.image_crop_ratio=0.95` (`dino_flow`) or `--policy.dinov3_crop_ratio=0.95` (`act`).
- **ODE step count sweep**: Evaluate a single `dino_flow` checkpoint with `--num_steps 4`, `--num_steps 8`, `--num_steps 10`.
- **ACT-DINO with flow matching**: `ACTION_OBJECTIVE=flow_matching USE_VAE=false ./examples/umi_relative_ee/dinov3/run_act_dinov3.sh`.

## Known Gaps

- No EMA weights for `dino_flow`.
- No RTC hook (`RTC_POLICIES`) wired for `dino_flow`.
- No 1D-UNet action head implemented (DiT only).
- Running `act` with `action_objective=flow_matching` re-evaluates the DINOv3 backbone on every ODE step (unlike `dino_flow`, which caches observation memory).
