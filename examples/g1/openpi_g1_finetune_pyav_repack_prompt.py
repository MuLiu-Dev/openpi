#!/usr/bin/env python3
"""Run G1 pi0.5 training with PyAV, LeRobot repacking, and task prompts."""

from __future__ import annotations

import dataclasses

import openpi_g1_finetune_pyav as _pyav


def _add_g1_repack_transform() -> None:
    import openpi_g1_finetune as entry

    import openpi.transforms as transforms

    original_make_config = entry._g1._make_config

    def make_config(args):
        train_config = original_make_config(args)
        repack_transform = transforms.Group(
            inputs=[
                transforms.RepackTransform(
                    {
                        "images": {
                            "head_cam": "observation.images.head_cam",
                            "left_gripper_cam": "observation.images.left_gripper_cam",
                        },
                        "state": "observation.state",
                        "actions": "action",
                        "prompt": "prompt",
                    }
                )
            ]
        )
        base_config = dataclasses.replace(train_config.data.base_config, repack_transforms=repack_transform)
        return dataclasses.replace(train_config, data=dataclasses.replace(train_config.data, base_config=base_config))

    entry._g1._make_config = make_config


if __name__ == "__main__":
    _pyav._set_lerobot_home_from_cli()
    _pyav._force_pyav()
    import openpi_g1_finetune as entry

    _add_g1_repack_transform()
    entry._g1._compute_norm_stats = entry._compute_norm_stats
    entry._g1.main()
