#!/usr/bin/env python3
"""Working entry point for the G1 pi0.5 training workflow.

This wrapper keeps the normalization-statistics pass colocated with the task's
OpenPI configuration.  It is intended to be copied alongside
``openpi_g1_train.py`` in the OpenPI checkout and invoked in its place.
"""

from __future__ import annotations

import numpy as np
import openpi_g1_train as _g1
import tqdm


def _compute_norm_stats(train_config, max_frames: int | None):
    """Compute statistics with precisely the transforms used by G1 training."""
    import openpi.shared.normalize as normalize
    import openpi.training.data_loader as data_loader

    data_config = train_config.data.create(train_config.assets_dirs, train_config.model)
    dataset = data_loader.create_torch_dataset(data_config, train_config.model.action_horizon, train_config.model)
    dataset = data_loader.TransformedDataset(
        dataset,
        [
            *data_config.repack_transforms.inputs,
            *data_config.data_transforms.inputs,
            _g1._RemoveStrings(),
        ],
    )
    if max_frames is not None and max_frames < len(dataset):
        num_batches = max_frames // train_config.batch_size
        shuffle = True
    else:
        num_batches = len(dataset) // train_config.batch_size
        shuffle = False
    loader = data_loader.TorchDataLoader(
        dataset,
        local_batch_size=train_config.batch_size,
        num_workers=train_config.num_workers,
        shuffle=shuffle,
        num_batches=num_batches,
    )
    stats = {key: normalize.RunningStats() for key in ("state", "actions")}
    for batch in tqdm.tqdm(loader, total=num_batches, desc="Computing normalization stats"):
        for key, running_stats in stats.items():
            running_stats.update(np.asarray(batch[key]))

    output_path = train_config.assets_dirs / data_config.repo_id
    normalize.save(output_path, {key: value.get_statistics() for key, value in stats.items()})
    print(f"NORM_STATS_OK path={output_path}")
    return output_path


if __name__ == "__main__":
    _g1._compute_norm_stats = _compute_norm_stats
    _g1.main()
