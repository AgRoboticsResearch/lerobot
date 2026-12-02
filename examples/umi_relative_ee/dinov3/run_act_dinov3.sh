#!/usr/bin/env bash
# Train Variant A: ACT with a DINOv3-S (vit_small_patch16_dinov3) backbone on
# the UMI relative-EE strawberry picking dataset.
set -euo pipefail

STEPS="${1:-100000}"
SEED="${2:-1000}"
SAVE_FREQ="${3:-10000}"

REPO="${UMI_REPO:-/mnt/data0/code/lerobots/lerobot-fei-v5.0-umi-unified}"
ARTIFACT_ROOT="${DINO_ROOT:-/mnt/data1/projects/dinov3_policies}"
TRAIN_REPO=sroi/sroiv2_strawberry_picking_lab_1459_occlusion
TRAIN_ROOT="${UMI_TRAIN_ROOT:-/mnt/data1/sroi/lerobot/sroiv2_strawberry_picking_lab_1459_occlusion}"
VAL_REPO=sroi/sroiv2_strawberry_picking_lab_validation
VAL_ROOT="${UMI_VAL_ROOT:-/mnt/data1/sroi/lerobot/sroiv2_strawberry_picking_lab_validation}"
VAL_FREQ="${VAL_FREQ:-10000}"
BATCH_SIZE="${BATCH_SIZE:-8}"
NUM_WORKERS="${NUM_WORKERS:-4}"
FREEZE="${FREEZE:-false}"
LR_BACKBONE="${LR_BACKBONE:-1e-6}"
ACTION_OBJECTIVE="${ACTION_OBJECTIVE:-l1}"
USE_VAE="${USE_VAE:-true}"
DINO_DEVICE="${DINO_DEVICE:-cuda}"
LOG_FREQ="${LOG_FREQ:-200}"
BACKBONE_INIT="${DINOV3_BACKBONE_INIT:-}"
FRUIT_ROOT="${FRUIT_SEG_ROOT:-}"
DINO_PRETRAINED=true
VARIANT=""
EXTRAS=(--extra training --extra dinov3)
SUPERVISION=()
if [[ -n "$BACKBONE_INIT" ]]; then
  VARIANT=_transfer
  DINO_PRETRAINED=false
  SUPERVISION+=(--dinov3_backbone_init="$BACKBONE_INIT")
fi
if [[ -n "$FRUIT_ROOT" ]]; then
  VARIANT+="_joint"
  EXTRAS+=(--extra scipy-dep)
  SUPERVISION+=(
    --policy.fruit_seg_queries="${FRUIT_SEG_QUERIES:-160}"
    --fruit_segmentation.root="$FRUIT_ROOT"
    --fruit_segmentation.loss_weight="${FRUIT_SEG_WEIGHT:-0.1}"
    --fruit_segmentation.batch_size="${FRUIT_SEG_BATCH_SIZE:-2}"
    --fruit_segmentation.num_workers="${FRUIT_SEG_WORKERS:-2}"
  )
  if [[ -n "${FRUIT_SEG_SUBSETS:-}" ]]; then
    SUPERVISION+=(--fruit_segmentation.subsets="$FRUIT_SEG_SUBSETS")
  fi
fi

RUN_NAME="act_dinov3_${ACTION_OBJECTIVE}${VARIANT}_seed${SEED}_${STEPS}steps"
OUT="$ARTIFACT_ROOT/train/$RUN_NAME"
LOG="$ARTIFACT_ROOT/logs/$RUN_NAME.log"

if [[ -e "$OUT" || -e "$LOG" ]] && [[ "${UMI_RESUME:-false}" != "true" ]]; then
  echo "Refusing to overwrite existing run: $OUT or $LOG" >&2
  exit 2
fi
mkdir -p "$ARTIFACT_ROOT/train" "$ARTIFACT_ROOT/logs"
cd "$REPO"

record_exit() {
  status=$?
  echo "[$(date '+%F %T')] exited $RUN_NAME status=$status" | tee -a "$LOG"
}
trap record_exit EXIT

COMMON=(
  examples/umi_relative_ee/train_umi_relative_ee.py
  --dataset.repo_id="$TRAIN_REPO"
  --dataset.root="$TRAIN_ROOT"
  --validation_dataset.repo_id="$VAL_REPO"
  --validation_dataset.root="$VAL_ROOT"
  --dataset.use_imagenet_stats=true
  --validation_dataset.use_imagenet_stats=true
  --dataset.video_backend=pyav
  --validation_dataset.video_backend=pyav
  --policy.device="$DINO_DEVICE"
  --policy.use_umi_relative_ee=true
  --policy.umi_rot6d_identity_norm=true
  --policy.push_to_hub=false
  --seed="$SEED"
  --steps="$STEPS"
  --batch_size="$BATCH_SIZE"
  --num_workers="$NUM_WORKERS"
  --prefetch_factor=4
  --persistent_workers=true
  --log_freq="$LOG_FREQ"
  --val_freq="$VAL_FREQ"
  --eval_freq=0
  --save_checkpoint=true
  --save_freq="$SAVE_FREQ"
  --output_dir="$OUT"
  --job_name="$RUN_NAME"
  --wandb.enable=false
)

POLICY=(
  --policy.type=act
  --policy.chunk_size=30
  --policy.n_action_steps=30
  --policy.vision_backbone=vit_small_patch16_dinov3
  --policy.dinov3_pretrained="$DINO_PRETRAINED"
  --policy.dinov3_image_size="${DINO_IMAGE_SIZE:-[240,320]}"
  --policy.freeze_vision_backbone="$FREEZE"
  --policy.action_objective="$ACTION_OBJECTIVE"
  --policy.use_vae="$USE_VAE"
  --policy.optimizer_lr=1e-5
  --policy.optimizer_lr_backbone="$LR_BACKBONE"
)

echo "[$(date '+%F %T')] starting $RUN_NAME on $DINO_DEVICE" | tee -a "$LOG"
if [[ "${UMI_RESUME:-false}" == "true" ]]; then
  RESUME_CFG="$OUT/checkpoints/last/pretrained_model/train_config.json"
  if [[ ! -f "$RESUME_CFG" ]]; then
    echo "[run] resume requested but $RESUME_CFG missing; aborting (checkpoint left intact)" >&2
    exit 3
  fi
  echo "[run] resume=true for $RUN_NAME from $RESUME_CFG" | tee -a "$LOG"
  HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}" PYTHONPATH=src uv run "${EXTRAS[@]}" python \
    examples/umi_relative_ee/train_umi_relative_ee.py \
    --config_path="$RESUME_CFG" \
    --resume=true \
    --output_dir="$OUT" \
    --job_name="$RUN_NAME" \
    --num_workers="$NUM_WORKERS" \
    --prefetch_factor=4 \
    --persistent_workers=true \
    --log_freq="$LOG_FREQ" \
    --val_freq="$VAL_FREQ" \
    --save_freq="$SAVE_FREQ" \
    --save_checkpoint=true \
    --policy.device="$DINO_DEVICE" \
    --wandb.enable=false \
    2>&1 | tee -a "$LOG"
  echo "[$(date '+%F %T')] completed $RUN_NAME" | tee -a "$LOG"
  exit 0
fi

HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}" PYTHONPATH=src uv run "${EXTRAS[@]}" python \
  "${COMMON[@]}" "${POLICY[@]}" "${SUPERVISION[@]}" 2>&1 | tee -a "$LOG"
echo "[$(date '+%F %T')] completed $RUN_NAME" | tee -a "$LOG"
