#!/usr/bin/env python

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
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

from typing import Any

import torch

from lerobot.processor import (
    AddBatchDimensionProcessorStep,
    DeviceProcessorStep,
    NormalizerProcessorStep,
    PolicyAction,
    PolicyProcessorPipeline,
    RenameObservationsProcessorStep,
    UmiAbsoluteActionsStep,
    UmiDeriveStateFromActionStep,
    UmiDropObsStateStep,
    UmiRelativeActionsStep,
    UmiRelativeStateStep,
    UnnormalizerProcessorStep,
    make_umi_cache_key,
    policy_action_to_transition,
    transition_to_policy_action,
)
from lerobot.utils.constants import POLICY_POSTPROCESSOR_DEFAULT_NAME, POLICY_PREPROCESSOR_DEFAULT_NAME

from .configuration_dino_flow import DinoFlowBaseConfig


def make_dino_flow_pre_post_processors(
    config: DinoFlowBaseConfig,
    dataset_stats: dict[str, dict[str, torch.Tensor]] | None = None,
) -> tuple[
    PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
    PolicyProcessorPipeline[PolicyAction, PolicyAction],
]:
    """Create pre- and post-processing pipelines for the DinoFlow policy."""

    cache_key = make_umi_cache_key()
    relative_step = UmiRelativeActionsStep(cache_key=cache_key)

    umi_state_steps = (
        [
            UmiDeriveStateFromActionStep(window=config.umi_state_window),
            relative_step,
            *([] if config.use_proprioception else [UmiDropObsStateStep()]),
            *([UmiRelativeStateStep(window=config.umi_state_window)] if config.use_proprioception else []),
        ]
        if config.use_umi_relative_ee
        else []
    )

    input_steps = [
        RenameObservationsProcessorStep(rename_map={}),
        AddBatchDimensionProcessorStep(),
        DeviceProcessorStep(device=config.device),
        *umi_state_steps,
        NormalizerProcessorStep(
            features={**config.input_features, **config.output_features},
            norm_map=config.normalization_mapping,
            stats=dataset_stats,
            device=config.device,
        ),
    ]
    output_steps = [
        UnnormalizerProcessorStep(
            features=config.output_features, norm_map=config.normalization_mapping, stats=dataset_stats
        ),
        *(
            [
                UmiAbsoluteActionsStep(
                    cache_key=cache_key,
                    relative_step=relative_step,
                    single_action_reference_steps=config.n_action_steps,
                )
            ]
            if config.use_umi_relative_ee
            else []
        ),
        DeviceProcessorStep(device="cpu"),
    ]

    return (
        PolicyProcessorPipeline[dict[str, Any], dict[str, Any]](
            steps=input_steps,
            name=POLICY_PREPROCESSOR_DEFAULT_NAME,
        ),
        PolicyProcessorPipeline[PolicyAction, PolicyAction](
            steps=output_steps,
            name=POLICY_POSTPROCESSOR_DEFAULT_NAME,
            to_transition=policy_action_to_transition,
            to_output=transition_to_policy_action,
        ),
    )
