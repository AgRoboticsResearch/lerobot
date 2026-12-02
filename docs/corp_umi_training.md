# CoRP for UMI Strawberry Picking

CoRP is available as `--policy.type=corp` in the LeRobot UMI relative-EE trainer. It tests whether a compact observation sequence and a one-block action transformer can retain the accuracy needed for strawberry picking while reducing inference latency. The local model has **36,550,026 parameters** with the current single-camera dataset. A real-data CPU smoke run completed training and checkpoint reload. The next experiment is a full GPU run on the same training and validation splits as DinoFlow.

## Policy design

The adaptation follows CoRP's learned-query resampler and cached action transformer. It uses the same pretrained DINOv3-S backbone as the other UMI DINOv3 policies and initializes the resampler and action head from scratch. A learned task token provides fixed strawberry-picking conditioning in place of the reference implementation's text encoder. [CoRP paper](https://arxiv.org/abs/2610.08183) · [Reference implementation](https://github.com/corp-policy/CoRP/tree/52445740aa9517ae396cc8fb14bae8fe5922f118)

1. DINOv3-S encodes each ImageNet-normalized `240 × 320` camera image as a `15 × 20` grid of spatial patch features. Learned queries cross-attend to the patches with 2D positions and a camera embedding, reducing 300 patches to 48 tokens per camera.
2. The policy appends the learned task token and a projected proprioception token to the compressed visual tokens. The current single-camera setup gives the action head a 50-token observation prefix.
3. A single 768-wide diffusion transformer (DiT) predicts flow velocity for a 30-step action chunk. Action tokens attend to the full chunk and the observation prefix. The prefix keys and values are computed once per chunk and reused across the 10 default Euler steps. The action queue executes 15 steps before requesting a new chunk.

The shared UMI processors convert recorded absolute 7D end-effector actions to 10D relative actions using a 6D rotation representation. The default state window derives 20 proprioceptive features from the current and previous poses. The postprocessor maps predicted relative actions back to absolute commands. Training uses flow-matching MSE and masks padded timesteps at episode boundaries. [Policy model](../src/lerobot/policies/corp/modeling_corp.py) · [Configuration](../src/lerobot/policies/corp/configuration_corp.py) · [UMI processors](../src/lerobot/policies/dino_flow/processor_dino_flow.py)

## Training

The launcher uses `sroi/sroiv2_strawberry_picking_lab_1459_occlusion` for training (1,459 episodes) and `sroi/sroiv2_strawberry_picking_lab_validation` for validation (100 episodes). Both datasets are 30 fps. The default dataset roots are under `/mnt/data1/sroi/lerobot/`. Set `UMI_TRAIN_ROOT` and `UMI_VAL_ROOT` if the local copies are elsewhere.

From the repository root in a GPU-enabled shell, run the following. The launcher uses batch size 8, PyAV decoding, AdamW with learning rates of `1e-4` for the head and `1e-5` for the backbone, and the shared DinoFlow cosine schedule.

```bash
export DINO_ROOT="$PWD/outputs/dinov3_training"
nvidia-smi &&
DINO_POLICY=corp VAL_FREQ=10000 \
  ./examples/umi_relative_ee/dinov3/run_dino_flow.sh 100000 1000 10000
```

The three positional arguments are total steps, seed, and checkpoint interval. The launcher saves the training log under `$DINO_ROOT/logs/` and the checkpoints under `$DINO_ROOT/train/corp_seed1000_100000steps/checkpoints/`. Resume an interrupted run from `checkpoints/last` by using the same output root and arguments.

```bash
UMI_RESUME=true DINO_POLICY=corp VAL_FREQ=10000 \
  ./examples/umi_relative_ee/dinov3/run_dino_flow.sh 100000 1000 10000
```

For a three-step CPU run through the same training entry point, use a separate output root. The first use requires access to the pretrained DINOv3-S weights or an existing Hugging Face cache.

```bash
DINO_ROOT="$PWD/outputs/corp_cpu_check" DINO_POLICY=corp DINO_DEVICE=cpu \
  BATCH_SIZE=1 NUM_WORKERS=0 VAL_FREQ=0 \
  ./examples/umi_relative_ee/dinov3/run_dino_flow.sh 3 1000 3
```

## Open-loop evaluation

Evaluate a checkpoint on all 100 validation episodes by leaving `--episode_indices` unset. Use the same episodes, sampling settings, and hardware for comparisons with ACT + DINOv3-S and DinoFlow.

```bash
run=corp_seed1000_100000steps
val_dataset=sroiv2_strawberry_picking_lab_validation

PYTHONPATH=src uv run --extra training --extra dinov3 python \
  examples/umi_relative_ee/eval_open_loop_dataset.py \
  --pretrained_path="$DINO_ROOT/train/$run/checkpoints/last/pretrained_model" \
  --dataset_root="${UMI_VAL_ROOT:-/mnt/data1/sroi/lerobot/$val_dataset}" \
  --repo_id="sroi/$val_dataset" \
  --output_dir="$DINO_ROOT/eval/$run"
```

Compare decoded translation, rotation, and gripper errors, trajectory jerk, and warm inference latency. To isolate sampling cost, rerun the same checkpoint with `--num_steps 4`, `8`, and `10`, using separate output directories. To measure the effect of visual compression, train with different `--policy.tokens_per_view` values through `train_umi_relative_ee.py` while holding the split and checkpoint step fixed. [DINOv3 baselines](dinov3_policies.md) · [Quick usage reference](../examples/umi_relative_ee/dinov3/README.md)

## Verification status

The December 2, 2026 CPU smoke run completed three optimizer steps on the real training dataset and saved a checkpoint. Open-loop evaluation reloaded that checkpoint and scored four queries across validation episodes 0 and 1 using four Euler steps. The focused policy regression suite passed 74 tests, including CoRP gradient and prefix-cache checks. The smoke run verifies the training and evaluation path. Model quality and GPU latency remain to be measured after full training.

Local smoke artifacts are in `outputs/corp_smoke/`, with the training log under `logs/`, the checkpoint under `train/corp_seed1000_3steps/`, and the metrics report under `eval_corp/`.
