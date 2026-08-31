#!/usr/bin/env python3
"""Compute stats or fine-tune pi0.5 on CRUZR S2 22D joint actions.

This entry point deliberately leaves ``train_pi05.py`` unchanged and replaces
only the dataset identity, action transforms, and policy metadata needed by the
controller-position-target dataset.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import train_pi05 as base

ACTION_DIMENSION = 22
REPO_ID = "local/cruzr_s2_pick_and_place_bottle_joints_v21_20260820"
CONFIG_NAME = "pi05_cruzr_s2_pick_and_place_bottle_joints"
ACTION_SCHEMA = "upper_body_joint_gripper_action_v1 (controller position targets)"


def _cruzr_joint_inputs(data: dict) -> dict:
    input_images = data["images"]
    expected = {"head", "wrist_left", "wrist_right"}
    if set(input_images) != expected:
        raise ValueError(f"Expected CRUZR cameras {sorted(expected)}, got {sorted(input_images)}")
    result = {
        "image": {
            "base_0_rgb": base._to_hwc(input_images["head"]),
            "left_wrist_0_rgb": base._to_hwc(input_images["wrist_left"]),
            "right_wrist_0_rgb": base._to_hwc(input_images["wrist_right"]),
        },
        "image_mask": {
            "base_0_rgb": np.True_,
            "left_wrist_0_rgb": np.True_,
            "right_wrist_0_rgb": np.True_,
        },
        "state": np.asarray(data["state"], dtype=np.float32),
    }
    if result["state"].shape != (24,):
        raise ValueError(f"Expected 24-dimensional CRUZR state, got {result['state'].shape}")
    if "actions" in data:
        actions = np.asarray(data["actions"], dtype=np.float32)
        if actions.shape[-1] != ACTION_DIMENSION:
            raise ValueError(f"Expected {ACTION_DIMENSION}-dimensional joint actions, got {actions.shape}")
        result["actions"] = actions
    if "prompt" in data:
        result["prompt"] = data["prompt"]
    return result


def _cruzr_joint_outputs(data: dict) -> dict:
    return {"actions": np.asarray(data["actions"][:, :ACTION_DIMENSION])}


_base_make_config = base._make_config


def _make_joint_config(args):
    config = _base_make_config(args)
    return dataclasses.replace(
        config,
        policy_metadata={
            "robot_type": "cruzr_s2_joint_position_control",
            "state_schema": "22 canonical joints + left/right measured gripper position",
            "action_schema": ACTION_SCHEMA,
        },
    )


def main() -> None:
    base.DEFAULT_REPO_ID = REPO_ID
    base.DEFAULT_CONFIG_NAME = CONFIG_NAME
    base._cruzr_inputs = _cruzr_joint_inputs
    base._cruzr_outputs = _cruzr_joint_outputs
    base._make_config = _make_joint_config
    base.main()


if __name__ == "__main__":
    main()
