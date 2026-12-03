#!/usr/bin/env python

# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import logging
from pprint import pformat

import torch

from lerobot.configs import DatasetConfig, PreTrainedConfig
from lerobot.configs.rewards import RewardModelConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.transforms import ImageTransforms
from lerobot.utils.constants import ACTION, IMAGENET_STATS, OBS_PREFIX, OBS_STATE, REWARD

from .dataset_metadata import LeRobotDatasetMetadata
from .lerobot_dataset import LeRobotDataset
from .multi_dataset import MultiLeRobotDataset
from .streaming_dataset import StreamingLeRobotDataset
from .umi_relative_ee_stats import compute_umi_relative_ee_stats


def resolve_delta_timestamps(
    cfg: PreTrainedConfig | RewardModelConfig, ds_meta: LeRobotDatasetMetadata
) -> dict[str, list] | None:
    """Resolves delta_timestamps by reading from the 'delta_indices' properties of the config.

    Args:
        cfg (PreTrainedConfig | RewardModelConfig): The config to read delta_indices from. Both
            ``PreTrainedConfig`` and concrete ``RewardModelConfig`` subclasses expose the
            ``{observation,action,reward}_delta_indices`` properties used below.
        ds_meta (LeRobotDatasetMetadata): The dataset from which features and fps are used to build
            delta_timestamps against.

    Returns:
        dict[str, list] | None: A dictionary of delta_timestamps, e.g.:
            {
                "observation.state": [-0.04, -0.02, 0]
                "observation.action": [-0.02, 0, 0.02]
            }
            returns `None` if the resulting dict is empty.
    """
    delta_timestamps = {}
    for key in ds_meta.features:
        if key == REWARD and cfg.reward_delta_indices is not None:
            delta_timestamps[key] = [i / ds_meta.fps for i in cfg.reward_delta_indices]
        if key == ACTION and cfg.action_delta_indices is not None:
            delta_timestamps[key] = [i / ds_meta.fps for i in cfg.action_delta_indices]
        if key.startswith(OBS_PREFIX) and cfg.observation_delta_indices is not None:
            obs_indices = cfg.observation_delta_indices
            if isinstance(obs_indices, dict):
                # 按特征名给窗(如图像 [0] 而 ee [-1..chunk]);字典必须覆盖数据集里
                # 全部 observation.* 特征,漏了就显式报错,不做静默缺省。
                if key not in obs_indices:
                    raise ValueError(
                        "observation_delta_indices in dict form must cover every observation "
                        f"feature of the dataset; missing {key!r}"
                    )
                delta_timestamps[key] = [i / ds_meta.fps for i in obs_indices[key]]
            else:
                delta_timestamps[key] = [i / ds_meta.fps for i in obs_indices]

    if len(delta_timestamps) == 0:
        delta_timestamps = None

    return delta_timestamps


def make_dataset(
    cfg: TrainPipelineConfig, dataset_config: DatasetConfig | None = None
) -> LeRobotDataset | MultiLeRobotDataset:
    """Handles the logic of setting up delta timestamps and image transforms before creating a dataset.

    Args:
        cfg (TrainPipelineConfig): A TrainPipelineConfig config which contains a DatasetConfig and a PreTrainedConfig.
        dataset_config: Optional dataset override used for offline validation.

    Raises:
        NotImplementedError: The MultiLeRobotDataset is currently deactivated.

    Returns:
        LeRobotDataset | MultiLeRobotDataset
    """
    is_validation = dataset_config is not None
    dataset_config = dataset_config or cfg.dataset
    trainable_config = cfg.trainable_config
    use_umi_relative_ee = bool(getattr(trainable_config, "use_umi_relative_ee", False))
    if use_umi_relative_ee and trainable_config.type not in {"act", "smolvla", "pi05", "multi_task_dit", "diffusion"}:
        raise ValueError(
            "UMI relative-EE training is supported for policy.type=act, smolvla, pi05, multi_task_dit, or diffusion."
        )
    if use_umi_relative_ee and dataset_config.streaming:
        raise ValueError("UMI relative-EE statistics require a non-streaming dataset.")

    image_transforms = (
        ImageTransforms(dataset_config.image_transforms) if dataset_config.image_transforms.enable else None
    )

    if isinstance(dataset_config.repo_id, str):
        ds_meta = LeRobotDatasetMetadata(
            dataset_config.repo_id, root=dataset_config.root, revision=dataset_config.revision
        )
        if use_umi_relative_ee:
            obs_deltas = trainable_config.observation_delta_indices
            uses_ee_column = isinstance(obs_deltas, dict) and "observation.ee" in obs_deltas
            pose_key = "observation.ee" if uses_ee_column else ACTION
            raw_pose = ds_meta.features.get(pose_key)
            raw_shape = None if raw_pose is None else tuple(raw_pose["shape"])
            if raw_shape != (7,):
                raise ValueError(
                    f"UMI relative EE requires raw '{pose_key}' shape [7] "
                    f"[xyz, axis-angle, gripper], got {raw_shape}."
                )
        delta_timestamps = resolve_delta_timestamps(trainable_config, ds_meta)
        if not dataset_config.streaming:
            dataset = LeRobotDataset(
                dataset_config.repo_id,
                root=dataset_config.root,
                episodes=dataset_config.episodes,
                delta_timestamps=delta_timestamps,
                image_transforms=image_transforms,
                revision=dataset_config.revision,
                video_backend=dataset_config.video_backend,
                return_uint8=True,
                tolerance_s=cfg.tolerance_s,
            )
        else:
            dataset = StreamingLeRobotDataset(
                dataset_config.repo_id,
                root=dataset_config.root,
                episodes=dataset_config.episodes,
                delta_timestamps=delta_timestamps,
                image_transforms=image_transforms,
                revision=dataset_config.revision,
                max_num_shards=cfg.num_workers,
                tolerance_s=cfg.tolerance_s,
                return_uint8=True,
            )
    else:
        raise NotImplementedError("The MultiLeRobotDataset isn't supported for now.")
        dataset = MultiLeRobotDataset(
            dataset_config.repo_id,
            # TODO(aliberts): add proper support for multi dataset
            # delta_timestamps=delta_timestamps,
            image_transforms=image_transforms,
            video_backend=dataset_config.video_backend,
        )
        logging.info(
            "Multiple datasets were provided. Applied the following index mapping to the provided datasets: "
            f"{pformat(dataset.repo_id_to_index, indent=2)}"
        )

    if use_umi_relative_ee:
        obs_deltas = trainable_config.observation_delta_indices
        uses_ee_column = isinstance(obs_deltas, dict) and "observation.ee" in obs_deltas
        if not is_validation:
            dataset.meta.stats.update(
                compute_umi_relative_ee_stats(
                    dataset.hf_dataset,
                    getattr(trainable_config, "chunk_size", None) or trainable_config.horizon,
                    identity_rot6d=bool(getattr(trainable_config, "umi_rot6d_identity_norm", False)),
                    use_ee_column=uses_ee_column,
                )
            )
        dataset.meta.info.features[ACTION] = {
            "dtype": "float32",
            "shape": [10],
            "names": [
                "dx",
                "dy",
                "dz",
                "rot6d_0",
                "rot6d_1",
                "rot6d_2",
                "rot6d_3",
                "rot6d_4",
                "rot6d_5",
                "gripper",
            ],
        }
        dataset.meta.info.features[OBS_STATE] = {
            "dtype": "float32",
            "shape": [20],
            "names": [f"umi_relative_state_{index}" for index in range(20)],
        }
        logging.info(
            "Prepared %s UMI relative-EE dataset for %s: raw action 7D -> model action 10D, "
            "derived state 20D",
            "validation" if is_validation else "training",
            trainable_config.type,
        )

    if dataset_config.use_imagenet_stats:
        for key in dataset.meta.camera_keys:
            dataset.meta.stats.setdefault(key, {})
            for stats_type, stats in IMAGENET_STATS.items():
                dataset.meta.stats[key][stats_type] = torch.tensor(stats, dtype=torch.float32)

    return dataset
