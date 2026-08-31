from __future__ import annotations

import pathlib
from unittest import mock

import pytest

from openpi.training import checkpoints
from openpi.training import config


@pytest.mark.parametrize(
    ("concurrency_limit", "checkpoint_mode"),
    [(None, "async"), (2, "sync")],
)
def test_checkpoint_manager_wires_orbax_concurrency_limit(
    tmp_path: pathlib.Path,
    concurrency_limit: int | None,
    checkpoint_mode: str,
) -> None:
    with (
        mock.patch.object(checkpoints.ocp, "PyTreeCheckpointHandler") as handler,
        mock.patch.object(checkpoints.ocp, "CheckpointManager") as manager,
    ):
        _, resuming = checkpoints.initialize_checkpoint_dir(
            tmp_path / "run",
            keep_period=5,
            overwrite=False,
            resume=False,
            save_concurrent_gb=concurrency_limit,
        )

    assert not resuming
    assert handler.call_args_list == [
        mock.call(save_concurrent_gb=concurrency_limit),
        mock.call(save_concurrent_gb=concurrency_limit),
    ]
    options = manager.call_args.kwargs["options"]
    assert options.enable_async_checkpointing is (checkpoint_mode == "async")


def test_train_config_rejects_non_positive_checkpoint_limit() -> None:
    with pytest.raises(ValueError, match="checkpoint_save_concurrent_gb"):
        config.TrainConfig(name="test", exp_name="test", checkpoint_save_concurrent_gb=0)
