#!/usr/bin/env python3
"""Ready-to-run G1 pi0.5 entry point for the installed OpenPI/LeRobot stack."""

from __future__ import annotations

import openpi_g1_finetune_pyav as _pyav


def _validate_batch(train_config) -> None:
    import openpi.training.data_loader as data_loader

    loader = data_loader.create_data_loader(
        train_config,
        sharding=None,
        shuffle=False,
        num_batches=1,
        framework="pytorch",
    )
    observation, actions = next(iter(loader))
    image_shapes = ", ".join(f"{key}:{tuple(value.shape)}" for key, value in observation.images.items())
    print(f"BATCH_OK state={tuple(observation.state.shape)} actions={tuple(actions.shape)} images={{{image_shapes}}}")


if __name__ == "__main__":
    _pyav._set_lerobot_home_from_cli()
    _pyav._force_pyav()

    import openpi_g1_finetune as entry
    from openpi_g1_finetune_pyav_repack_prompt import _add_g1_repack_transform

    _add_g1_repack_transform()
    entry._g1._compute_norm_stats = entry._compute_norm_stats
    entry._g1._validate_norm_stats = _validate_batch
    entry._g1.main()
