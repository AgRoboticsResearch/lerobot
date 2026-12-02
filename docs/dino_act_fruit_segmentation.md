# Fruit Supervision for DINOv3 ACT

DINOv3 ACT can learn fruit detection and action prediction through the same visual backbone. A class-agnostic instance head gives the backbone supervision for where each visible fruit is and where its boundary lies. The experiment is whether that supervision improves held-out picking behavior, especially with overlapping or occluded fruit.

## Data and checkpoint compatibility

The sibling `strawberry_detection` project exports Posttrain-v3 as YOLO polygons under `/mnt/data1/strawberry_detection/data/extra_fruit_posttrain_v3`. The main export has 115,144 training, 7,442 validation, and 8,360 test images across 27 datasets. The five OOD collections are separate. The v3 Stage 2 runs on this host use YOLO26m-seg at 640 resolution. Their weights belong to a different architecture, so this implementation trains ACT's timm DINOv3-S directly on the v3 labels. The sibling's frozen ViT-B detector is also a different encoder size. [v3 export notes](/home/zfei/code/sroi/strawberry_detection/docs/posttrain_v3_export.md)

The starting recipe uses `strawberry_Dyson_RGB_032` and `strawberry_samples_033`, totaling 3,029 training and 206 validation images. The loader reads the main export manifest, pairs each image with its class-0 polygon file, and keeps every polygon as a separate instance. Stage 1 and joint training read v3 `train` only. The UMI policy still uses the 1,459-episode occlusion training set and the existing 100-episode held-out set.

The two strawberry subsets narrow the domain and reduce overlap risk. Audit scene and capture-session provenance against UMI validation before adding SROI-adjacent pools such as `strawberry_fruit_slam_032` or `strawberry_spi_oak_*`. A file-level split check cannot establish that camera frames are independent across the two projects. For larger or denser subsets, check the instance counts and adjust the query budget. The loader rejects images whose instance count exceeds that budget.

## Training approaches

| Approach | Shared encoder update | What it tests |
| --- | --- | --- |
| Action-only ACT | Initialize from the original DINOv3-S and train on action loss | Reference for gains in action quality and changes in latency |
| Fruit pretraining, then ACT | Train on v3 boxes and masks, export only the encoder, and initialize a new ACT model | Whether the fruit-adapted initialization improves action learning. Run both a frozen-backbone probe and a low-LR fine-tune to see how much the action task needs to change those features. |
| Joint ACT and segmentation | Use one UMI batch and one labelled v3 batch per optimizer step, with a shared backbone | Whether continued fruit supervision helps the action model while keeping fruit predictions available |
| Transfer followed by joint training | Start the joint run from the v3-adapted encoder with fresh action and instance heads | Whether a fruit-adapted initialization helps joint training converge faster or retain more useful visual features |

The first comparison should keep the ACT objective, action update budget, backbone LR, seed, and UMI split fixed. Use the transfer and joint runs to distinguish better initialization from the effect of ongoing visual supervision. A later experiment can use reviewed instance labels on UMI training frames and compute both losses from the same image. Another experiment can feed high-confidence fruit-query embeddings into ACT as extra observations. Both require separate comparisons because they change how the policy uses supervision or sees the scene. The class-0 labels identify visible fruit instances. Picking-target identity, ripeness, and stem location would need additional labels.

## Model and loss

The instance head consumes the same final DINOv3-S patch grid as ACT. A two-layer decoder with 160 learned queries predicts one objectness logit, a normalized box, and an instance mask per query. With `240 × 320` inputs the head consumes a `15 × 20` patch grid and predicts `60 × 80` masks. The image and polygon coordinates use the same resize geometry. Small-fruit detail is limited by that output grid. Increase the image size for a resolution ablation and keep it fixed across the arms being compared.

Hungarian matching assigns each annotated fruit to one query using objectness, box L1 and generalized IoU, and mask BCE and Dice. Unmatched queries train as background. Joint updates optimize `L_action + λ L_fruit`, with `λ = 0.1` as the starting value. The independent image batches allow joint training when UMI frames carry actions but no masks. The regular ACT action path uses its original preprocessing and prediction interface. For a joint checkpoint, `ACTPolicy.predict_action_and_fruit()` accepts a preprocessed batch and returns the normalized action chunk and per-camera objectness logits, normalized `xyxy` boxes, and mask logits from one backbone pass per camera. Apply the ACT action postprocessor to convert the normalized chunk to robot commands. [Instance head and loss](../src/lerobot/policies/fruit_segmentation.py) · [ACT integration](../src/lerobot/policies/act/modeling_act.py)

## Launch from the repository root

The standalone pretrainer and the joint training arm use the `training`, `dinov3`, and `scipy-dep` extras. Run the full experiments from a GPU-enabled shell. The paths below use separate run names so that transfer, joint, and hybrid checkpoints can coexist.

```bash
export DINO_ROOT="$PWD/outputs/act_fruit"
V3=/mnt/data1/strawberry_detection/data/extra_fruit_posttrain_v3

PYTHONPATH=src uv run --extra training --extra dinov3 --extra scipy-dep python \
  examples/umi_relative_ee/dinov3/train_fruit_segmentation.py train \
  --root "$V3" --output-dir "$DINO_ROOT/pretrain" \
  --steps 10000 --save-freq 2000 --seed 1000
```

Use the standalone fruit evaluation command below to select and record a checkpoint on v3 validation. In the example, `step-010000` is the final checkpoint.

```bash
BACKBONE="$DINO_ROOT/pretrain/step-010000/backbone.safetensors"
LAUNCH=./examples/umi_relative_ee/dinov3/run_act_dinov3.sh

# Action-only reference
"$LAUNCH" 100000 1000 10000

# Transfer, then action-only training
DINOV3_BACKBONE_INIT="$BACKBONE" "$LAUNCH" 100000 1000 10000

# Joint training from the original DINOv3 initialization
FRUIT_SEG_ROOT="$V3" "$LAUNCH" 100000 1000 10000

# Joint training from the fruit-adapted DINOv3 initialization
DINOV3_BACKBONE_INIT="$BACKBONE" FRUIT_SEG_ROOT="$V3" "$LAUNCH" 100000 1000 10000
```

Run the arms individually on a shared GPU. `FRUIT_SEG_BATCH_SIZE` defaults to `2` and `FRUIT_SEG_WEIGHT` to `0.1`. `FRUIT_SEG_SUBSETS` takes a JSON list of dataset names. Use `FRUIT_SEG_QUERIES` to change the query budget. Set `UMI_RESUME=true` with the original variant variables, output directory, and positional arguments to resume an ACT run. The standalone pretrainer exports model weights at each save interval. Those exports support evaluation and ACT initialization.

For a frozen transfer probe, set `FREEZE=true` on the transfer-only command and use a separate `DINO_ROOT`. Use a separate output root for repeated seeds with other settings such as a different loss weight.

## Evaluation

The fruit evaluator accepts either a standalone detector checkpoint or the `pretrained_model` directory of a joint ACT checkpoint. It reports score-ranked single-class box AP50 and mask AP50 on the model's raster grid. These diagnostics use the v3 export annotations and do not share the native mask resolution or COCO evaluation protocol of the sibling project's detector results. Make checkpoint choices on v3 `val` and reserve `test` for the selected model. For custom training subsets, pass the corresponding dataset names through the evaluator's `--subsets` flag.

```bash
PYTHONPATH=src uv run --extra training --extra dinov3 --extra scipy-dep python \
  examples/umi_relative_ee/dinov3/train_fruit_segmentation.py eval \
  --root "$V3" --checkpoint "$DINO_ROOT/pretrain/step-010000" \
  --split val --report "$DINO_ROOT/pretrain/val_step_010000.json"

PYTHONPATH=src uv run --extra training --extra dinov3 python \
  examples/umi_relative_ee/eval_open_loop_dataset.py \
  --pretrained_path="$DINO_ROOT/train/act_dinov3_l1_joint_seed1000_100000steps/checkpoints/last/pretrained_model" \
  --dataset_root=/mnt/data1/sroi/lerobot/sroiv2_strawberry_picking_lab_validation \
  --repo_id=sroi/sroiv2_strawberry_picking_lab_validation \
  --output_dir="$DINO_ROOT/eval/joint"
```

Compare decoded translation, rotation, gripper errors, and trajectory jerk on the same UMI episodes and query frames. Report action-only latency and, if the application will consume detections, time the combined inference call separately. Track picking success in matched real-robot trials to determine whether improvements in visual or open-loop metrics change the task outcome.

## Verification status

The December 2, 2026 CPU smoke runs completed two updates each for detector pretraining, transfer to ACT, joint training, and transfer followed by joint training. The fruit evaluator reloaded the standalone and joint checkpoints and scored four v3 validation images. The action evaluator reloaded the joint checkpoint and scored four queries across two UMI validation episodes. These runs verify the training and evaluation paths. Full GPU runs and picking-quality comparisons remain pending. Local smoke checkpoints and reports are under `outputs/act_fruit_smoke/`.
