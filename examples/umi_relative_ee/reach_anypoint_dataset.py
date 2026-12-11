"""Compatibility imports for the shared Reach AnyPoint dataset adapter."""

from lerobot.datasets.reach_anypoint_dataset import (
    ReachAnyPointDataset,
    make_action_window,
    make_reach_anypoint_dataset,
    train_with_reach_anypoint,
)

__all__ = [
    "ReachAnyPointDataset", "make_action_window",
    "make_reach_anypoint_dataset", "train_with_reach_anypoint",
]
