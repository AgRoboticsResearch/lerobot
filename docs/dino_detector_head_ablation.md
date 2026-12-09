# Which detector changes close the RF-DETR gap?

On 7,442 main v3 validation images, the 480 × 640 DINOv3-S detector achieved 8.71% native-mask COCO mAP. Archived RF-DETR-Seg XL predictions achieved 54.62% under the same scorer. At IoU 0.75, an optimal one-to-one assignment could recover 16.24% and 69.31% of ground-truth instances, respectively, from each model's top 100 detections. These numbers motivate testing the quality of the masks before changing confidence calibration.

## Controlled experiment

| Arm | Backbone features available to detector | Mask pixel features |
|---|---|---|
| Archived baseline | Block 12 | Bilinear upsampling |
| baseline_dense | Block 12 | Bilinear plus learned subpatch detail |
| taps_original | Blocks 3, 6, 9 and 12 | Bilinear upsampling |
| taps_dense | Blocks 3, 6, 9 and 12 | Bilinear plus learned subpatch detail |

Each intermediate feature map uses the encoder's final normalization. Three scalar weights control the contributions of the earlier maps, starting at zero. The dense mask branch learns a 1 × 1 projection to 16 sets of 32 channels per patch. Pixel shuffle puts those features at distinct locations on the existing 120 × 160 mask grid. Zero-initializing the projection preserves the original predictions. The query decoder, losses and box head are shared across arms.

All four runs use seed 1000, all 115,144 main v3 training images, 50,000 updates at batch size four, 256 queries, 480 × 640 images, and an unfrozen DINOv3-S. The head and backbone learning rates are 0.0001 and 0.00001. The original 50,000-step checkpoint supplies the baseline. The added branches preserve initialization and the training sampler's starting RNG state. The experiment uses one seed. It estimates the effect of these two specific modifications at this training budget.

## Evaluation and interpretation

Score the terminal checkpoints against the original-frame masks on the same 7,442 validation images with the pre-existing native COCO scorer. Keep the top 100 predictions and the 0.0001 score floor. Record mask mAP, AP50, AP75, AP by size, one-to-one oracle recall at IoU 0.50 and 0.75, and both direct and mask-derived box AP. Compare each changed factor at both settings of the other factor. For example, subtract baseline_dense from taps_dense to measure the effect of the earlier features when learned upsampling is active.

Two additional diagnostics use the existing predictions or labels. Clipping the baseline masks to their corresponding predicted boxes tests mask spillover with the scores and model weights held fixed. Rendering the actual 120 × 160 supervision masks back to native image size on a seeded sample measures how closely perfect reproduction of the training labels would match native ground truth.

Run outputs, logs, per-arm JSONs and the final comparison are under `/mnt/data1/temp/dinov3_s_full_v3_head_feature_ablation`. The reference metrics are in `reference.json`. The completed comparison is generated as `RESULTS.md`. RF-DETR uses its own segmentation pretraining, detector architecture, training exposure and preprocessing. This experiment holds those differences outside the DINO factorial comparison.

## Findings before retraining

On all 7,442 validation images, clipping each baseline mask to its own predicted box increased native mask mAP from 8.71% to 12.48%, AP75 from 5.41% to 7.54%, and one-to-one mask recall at IoU 0.75 from 16.24% to 21.05%. This recovers 3.77 percentage points of the original 45.91-point mAP gap with the same queries and scores. The architecture comparison keeps the original unclipped evaluation.

On a seeded uniform sample of 744 validation images (12,281 instances), I compared the actual training-target rasterizer with masks made by area-averaging the native COCO ground truth. Each mask was enlarged to native size using the evaluation decoder. The table gives the fraction of instances reaching IoU 0.75 against the native annotation.

| Mask construction | All | Small | Medium | Large |
|---|---:|---:|---:|---:|
| Training polygon drawn directly at 120 × 160 | 34.72% | 17.82% | 46.81% | 99.42% |
| Native mask area-averaged to 120 × 160 | 74.26% | 53.43% | 99.09% | 100.00% |
| Native mask area-averaged to 240 × 320 | 92.48% | 86.20% | 100.00% | 100.00% |

These are label-fidelity measurements. A model can deviate from its training targets, so these percentages do not bound achievable AP. The same-grid comparison identifies a supervision mismatch independently of the backbone and decoder. A follow-up training comparison can change only the rasterizer at 120 × 160 and keep the archived baseline recipe. Evaluating native masks is important for that comparison, because evaluating against the same low-resolution renderer would reward reproducing its errors.

## Testing query decoder capacity

The follow-up compares 2 versus 6 Transformer decoder layers at head widths 128 and 256. The archived 2-layer, width-128 run is the control. Each new arm uses only the last encoder block, bilinear mask upsampling, 32 mask channels, 256 queries and the original mask targets. Widening also widens the input projection, query embeddings, feedforward layers and box predictor; depth changes only the Transformer decoder stack. The four arms have the same initial sampler RNG state. All train on the full main split with the original backbone and head learning rates and 50,000 updates. All checkpoints use the same native validation scorer without box clipping.

A separate diagnostic freezes the original detector. For each labeled instance it selects the best of the detector's 256 raw masks by IoU and records its coverage. It then fits only that instance's 32 mask coefficients to its known training-grid target while holding every pixel feature fixed. Each instance retains its best observed IoU during fitting. This measures recoverable mask information the query predictions did not use. It uses target identities, ignores ranking, and allows query reuse. It is an oracle diagnostic on 128 seeded validation images. End-to-end native COCO AP from the trained variants tests whether additional trainable capacity realizes those gains.

Outputs are under `/mnt/data1/temp/dinov3_s_full_v3_query_decoder_capacity`. The batch-one GPU latency benchmark uses 20 warmup and 100 timed forward passes per architecture with synthetic 480 × 640 inputs. Each training arm writes its terminal checkpoint, three native COCO metric files, and a training log. The queue writes the comparison to `RESULTS.md` after scoring.
