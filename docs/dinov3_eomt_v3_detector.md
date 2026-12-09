# Full-v3 DINOv3 fruit instance detector

The comparison target is the archived RF-DETR-Seg XL epoch-17 model. For this experiment, comparable means that both native mask and mask-extent box COCO mAP are within three absolute percentage points of RF-DETR or better on the held-out main v3 test split. The models can have different sizes, inference resolutions and running times.

## Starting evidence

| Detector | Training | Validation box mAP | Validation mask mAP | Mask AP50 | Mask AP75 | Small mask AP |
|---|---|---:|---:|---:|---:|---:|
| DINOv3-S and 6 × 256 query head | Full v3, 50k updates | 14.66% | 13.89% | 34.31% | 9.56% | 6.72% |
| DINOv3-B and EoMT fruit checkpoint | V2, epoch 36 (zero-indexed) | 47.93% | 46.91% | 78.28% | 50.56% | 32.81% |
| RF-DETR-Seg XL | V2, epoch 17 (zero-indexed) | 57.57% | 54.62% | 85.44% | 59.80% | 40.14% |

The last two rows use archived predictions at 672 pixels, filtered to the exact 7,442 main v3 validation images and scored against 130,704 native annotations. The checkpoint fingerprints match the archived prediction files. The v2-to-v3 image-hash audit found every one of the 115,144 v3 training, 7,442 validation and 8,360 test images in its corresponding v2 split, and zero intersections with either other v2 split.

EoMT inserts learned instance queries into the final three DINOv3-B encoder blocks, predicts masks with learned upsampling, and supervises four intermediate/final predictions. The starting weights include COCO segmentation pretraining and fruit-v2 training. This is a detector recipe comparison. The transition from the small detector also changes backbone size, pretraining, exposure, loss, and preprocessing, so the mAP difference cannot be attributed solely to its head.

## Experiments

1. Score the two archived prediction sets with the same native COCO scorer, maximum 100 detections per image, score floor 0.0001, and boxes from mask extent.
2. Run a fixed seed-1000 pilot on 384 validation images. Compare a 672, 896 and 1,024 pixel square canvas with identical weights. For each resolution compare class probability alone with class probability multiplied by average foreground mask confidence on the output grid.
3. Probe disconnected foreground on the archived pilot predictions. Keep components at least 5% of the largest component's area, or only those tied for largest area. Compare with the original masks. An isolated distant fragment can enlarge the mask bounding box even when the mask IoU changes little.
4. Fine-tune the complete DINOv3-B and EoMT network on all 115,144 main v3 images for three epochs at 768 × 768, batch four, starting from the verified fruit checkpoint. The labels are rendered from polygons at native resolution before training transforms. Use the upstream Hungarian assignment, point-sampled mask and Dice losses, classification loss, and optimizer parameter groups. Set the base LR to 2e-5 with 150/300-step warmup. The dataset size is divisible by four, giving 28,786 optimizer updates per epoch and 86,358 in total.
5. Choose the epoch on pilot mask AP. Validate that checkpoint and the unchanged source at the same inference settings on the full validation split. Compare global inference with a global view plus four overlapping crops, discard crop-edge truncations, and suppress duplicate masks by mask IoU. The final postprocessing choice uses the smaller of the box and mask margins against RF-DETR on validation.
6. Export the locked detector and evaluate both it and the exact RF reference on the same 8,360 test images. Each method receives the same image and original-frame ground truth, with a 100-instance scoring cap. Final metrics are written to RESULTS.md in the run directory. The report records whether the two-metric target was reached.

## Running the experiment

The launcher uses the strawberry project's EoMT implementation and matched evaluator, the local DINOv3-B backbone under /mnt/data0/models, and the py310 environment. On this host the base environment's wandb needs protobuf 6.31.1. A run-local environment inherits py310 and supplies that version. The launcher serializes stages and records successful completion in the output directory.

```bash
root=/mnt/data1/temp/dinov3_eomt_full_v3_rf_comparison
/home/zfei/anaconda3/envs/py310/bin/python -m venv --without-pip --system-site-packages "$root/training_env"
uv pip install --python "$root/training_env/bin/python" 'protobuf==6.31.1'
bash examples/umi_relative_ee/dinov3/eomt/run.sh "$root"
```

After export, use the detector configuration and safetensors weights together. Each output row contains a class-agnostic score, an original-image xywh bounding box and a native COCO RLE mask.

```bash
"$root/training_env/bin/python" examples/umi_relative_ee/dinov3/eomt/predict.py \
  "$root/detector.json" fruit.jpg detections.json
```

If the selected validation detector is still over three points behind in either metric, the queue runs an additional paired experiment before unlocking test evaluation. Both arms start from the same selected v3 checkpoint with the same seed and optimizer and train for one additional full epoch. One continues the existing losses. The other adds horizontal and vertical projection Dice loss for matched masks, weighted by one. This tests whether penalizing foreground outside an object's extent improves its mask-derived box. The stronger pilot arm is evaluated on full validation, and replaces the incumbent only if it improves the worse of the two RF-DETR-relative margins. Model selection ends before either detector sees the test evaluator.

The 672-pixel source inference replay matched archived pilot mask AP within 0.001 percentage points. Weighting class scores by predicted mask confidence lowered pilot mask mAP from 45.20% to 43.39%. Keeping only the largest connected component improved pilot box mAP from 46.31% to 47.19%, with a smaller mask mAP gain from 45.20% to 45.57%. These numbers describe the 384-image pilot.

The exported starting checkpoint in `starting_detector/` is usable before the final run completes. Its safetensors file passed strict reload and every tensor matched the source state. The single-image entry point produced original-frame RLE masks and xywh boxes on a held-out validation image.

| Source model, 384 validation images | Class score mask mAP | Class score box mAP | Quality-weighted mask mAP | Quality-weighted box mAP |
|---|---:|---:|---:|---:|
| 672 px | 45.20% | 46.31% | 43.39% | 44.55% |
| 896 px | 47.39% | 46.62% | 46.05% | 45.64% |
| 1,024 px | 46.95% | 44.65% | 45.92% | 44.39% |

The 896-pixel class-score setting won the validation pilot. RF-DETR scored 52.88% mask mAP and 55.82% box mAP on these same 384 images.
