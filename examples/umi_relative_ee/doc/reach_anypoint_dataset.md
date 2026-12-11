# Reach AnyPoint generated motion datasets

Dataset processing and export belong to `/home/wenli/reach-anypoint`. Training
and inference belong to this repository. The adapter has no import or runtime
code dependency on the data engine; only the exported dataset is needed.

## Entry points

The example-local [dataset adapter](../reach_anypoint_dataset.py) recognizes
`annotations/reach_anypoint/manifest.json` under a local dataset root and uses
`ReachAnyPointDataset`. Existing
`train_umi_relative_ee.py`, `train_relative_ee_processor.py`, and
`train_pi05_lora.py` all install this factory for the duration of their training
call, restoring the trainer's original factory afterward, including on failure.
The standard training factory also detects this manifest and uses the shared implementation in
`src/lerobot/datasets/reach_anypoint_dataset.py`. The example module re-exports it.
The example entrypoints above remain supported; motion-window logic is shared.
Ordinary SROI datasets without these annotations use the standard factory.
Checkpoint inference
uses the existing saved UMI processors and existing deployment entrypoints.

```bash
cd /home/wenli/lerobot-umi
conda activate py312
PYTHONPATH=src python examples/umi_relative_ee/train_umi_relative_ee.py \
  --dataset.repo_id=local/reachanypoint_30fps_20261013 \
  --dataset.root=/home/wenli/reach-anypoint/generated_datasets/reachanypoint_30fps_20261013 \
  --policy.type=act --policy.use_umi_relative_ee=true \
  --policy.push_to_hub=false \
  --policy.chunk_size=30 --policy.n_action_steps=30 \
  --policy.device=cuda --output_dir=outputs/train/reachanypoint_act
```

`policy.push_to_hub` defaults to true and requires a `repo_id`; pass
`--policy.push_to_hub=false` unless the model is meant to be published.

Use the usual policy/checkpoint and optimization arguments for SmolVLA or pi05.
Select a Python 3.12 environment with this checkout's training dependencies.
Non-streaming UMI mode is required. Set `drop_n_last_frames=0` if the policy has
that option: each exported episode contains exactly one observed image.
Validation roots are detected separately and can use either compatible generated
annotations or ordinary SROI data. The existing trainer uses training stats for
normalizing validation inputs.

## Stored contract

The base dataset is LeRobot v3: RGB video, indices, tasks and current raw 7D
camera-link action, one observation per episode. It supplies observation indexing,
video decoding and image transforms. Future planning labels are independent NPZ
files indexed by episode in `annotations/reach_anypoint/manifest.json`.
Manifest schema version is 1, or 2 when target masks are stored, and format is
`reach_anypoint_lerobot_motion_chunks`.
The action frame is `observation_camera_link` and FPS matches the base dataset.

Each label contains:

- `action_camera_ref_7d`: `[N,7]` absolute camera-link target poses in a fixed
  reference equal to the observation camera_link, `[xyz, axis-angle, gripper]`.
- `trajectory_time_s`: `[N]`, `arange(N)/fps`, starting at current pose time zero.
- `previous_state_camera_ref_7d`: `[7]`, previous observed camera-link pose in the
  same fixed reference, or an explicitly recorded previous=current assumption.
- `target_mask` (schema 2): `[H, W]` uint8 0/255 mask of the approached target on
  the observation image grid; `conditioning.target_mask` in the manifest names the
  label key, the image key, the grid and the encoding.

Positions are meters; rotation vectors are radians; gripper is 0 closed / 1 open.
Current pose must be identity in the local reference. The data engine converts
optical-frame TCP paths into these camera-link targets before export. Do not
reinterpret source XYZ as camera-link XYZ or concatenate paths from neighboring
observations. Source episode/frame/time and label policies remain in the manifest.

## Processor boundary

For H targets the adapter returns raw `[H+1,7]`:

```text
[previous, current, planned_target_1, ...]
  -> UmiDeriveStateFromActionStep
state [2,7] = [previous, current]
action [H,7] = [current, planned_target_1, ...]
  -> existing UMI relative processors
state [20], action [H,10]
```

The chunk starts with current/identity at time zero. Short paths repeat terminal
pose and mark padded targets; long paths use the first H ticks. The adapter
computes action/state statistics from the exact unpadded targets and history.
Training stats require at least two selected observations. Model-facing metadata
is updated in memory to 10D action and 20D state; disk labels are not rewritten.
Split by original source episode/session, not the exported one-frame episodes.

For ACT, `--policy.reach_anypoint_full_trajectory=true` samples long labels
across their entire duration, retaining the current pose and the final target.
It selects original poses at approximately uniform time intervals and retains
terminal padding for shorter labels. Model output positions are waypoints.
Execution timing and collision checks between them are downstream concerns.

## Target mask channel

With `--policy.concat_target_mask=true` the adapter appends each observation's
label mask after RGB as a fourth uint8 channel of `observation.images.camera`,
after the base dataset's image transforms, and declares a four-channel feature to
the policy. The base files and their three-channel statistics are not rewritten.
The camera statistics gain one fixed mask channel, mean 0 and std 1, so the usual
1/255 scaling leaves the mask at 0/1. These are a convention, not a measurement:
normalizing a sparse binary channel by its own mean and standard deviation would
amplify it far beyond the colour channels.

ACT widens its ResNet stem to the number of image channels. The pretrained RGB
filters are copied, the mask filters start at zero and the random stream is left
untouched, so with the same seed every other parameter initializes exactly as for
RGB and the new channel learns from the first step. Existing three-channel
checkpoints are unaffected.

The flag is checked against the data. It needs a schema 2 dataset and
`policy.type=act`; other policies sharing this adapter do not read the fourth
channel. A validation root must be exported with target masks as well. Without
the flag a schema 2 dataset trains exactly like schema 1, with the mask ignored.
The same flag and a four-channel observation are required at inference: the mask
must come from the same segmentation model and the same image grid as in the
exported labels. The deployment scripts still build three-channel images.

The example training entrypoints import `lerobot.policies` before parsing so that
`--policy.type` has registered choices, as `lerobot_train` does.
