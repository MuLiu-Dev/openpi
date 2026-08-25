#!/usr/bin/env python3
"""Resume the existing G1 pi0.5 run for 10k more optimizer steps.

This is a true resume: model parameters, AdamW state, EMA parameters, and the
step counter are restored from the latest checkpoint in the existing experiment.
The original learning-rate schedule has already decayed to 5e-6, so the extra
steps continue at that terminal learning rate.
"""

from __future__ import annotations

import argparse
import dataclasses
import os
from pathlib import Path

import g1_resume_10k_config as defaults


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lerobot-home", type=Path, default=defaults.LEROBOT_HOME)
    parser.add_argument("--checkpoint-dir", type=Path, default=defaults.CHECKPOINT_DIR)
    parser.add_argument("--assets-base-dir", type=Path, default=defaults.ASSETS_BASE_DIR)
    parser.add_argument("--repo-id", default=defaults.REPO_ID)
    parser.add_argument("--prompt", default=defaults.PROMPT)
    parser.add_argument("--target-total-steps", type=int, default=defaults.TARGET_TOTAL_STEPS)
    parser.add_argument("--batch-size", type=int, default=defaults.BATCH_SIZE)
    parser.add_argument("--num-workers", type=int, default=defaults.NUM_WORKERS)
    parser.add_argument("--save-interval", type=int, default=defaults.SAVE_INTERVAL)
    args = parser.parse_args()

    if args.target_total_steps <= 0 or args.batch_size <= 0 or args.save_interval <= 0:
        raise ValueError("Target steps, batch size, and save interval must be positive")
    if args.num_workers < 0:
        raise ValueError("Number of workers cannot be negative")
    return args


def _checkpoint_steps(checkpoint_dir: Path) -> list[int]:
    return sorted(int(path.name) for path in checkpoint_dir.iterdir() if path.is_dir() and path.name.isdigit())


def _validate_paths(args: argparse.Namespace) -> tuple[Path, int]:
    checkpoint_dir = args.checkpoint_dir.resolve()
    if not checkpoint_dir.is_dir():
        raise FileNotFoundError(f"Checkpoint experiment directory not found: {checkpoint_dir}")
    if checkpoint_dir.parent.name != defaults.CONFIG_NAME:
        raise ValueError(
            f"Expected checkpoint config directory {defaults.CONFIG_NAME!r}, got {checkpoint_dir.parent.name!r}"
        )

    source_dir = checkpoint_dir / str(defaults.SOURCE_CHECKPOINT_STEP)
    for item in ("_CHECKPOINT_METADATA", "params", "train_state"):
        if not (source_dir / item).exists():
            raise FileNotFoundError(f"Required source-checkpoint item not found: {source_dir / item}")

    steps = _checkpoint_steps(checkpoint_dir)
    if not steps:
        raise FileNotFoundError(f"No numeric checkpoints found in {checkpoint_dir}")
    latest_step = steps[-1]
    if latest_step < defaults.SOURCE_CHECKPOINT_STEP:
        raise ValueError(
            f"Latest checkpoint {latest_step} is older than required step {defaults.SOURCE_CHECKPOINT_STEP}"
        )
    if latest_step + 1 >= args.target_total_steps:
        raise ValueError(
            f"Latest checkpoint {latest_step} has already reached target total step {args.target_total_steps}"
        )

    dataset_dir = args.lerobot_home.resolve() / args.repo_id
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"LeRobot dataset not found: {dataset_dir}")
    norm_stats = args.assets_base_dir.resolve() / defaults.CONFIG_NAME / args.repo_id / "norm_stats.json"
    if not norm_stats.is_file():
        raise FileNotFoundError(f"Normalization statistics not found: {norm_stats}")
    return checkpoint_dir, latest_step


def main() -> None:
    args = _parse_args()
    checkpoint_dir, latest_step = _validate_paths(args)

    # These must be set before the first JAX import. Force on-demand allocation
    # even when this entry point is invoked without the monitoring wrapper.
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    os.environ.pop("XLA_PYTHON_CLIENT_MEM_FRACTION", None)

    # LeRobot reads this during import, so it must be set before importing the
    # dataset or any OpenPI training modules.
    os.environ["HF_LEROBOT_HOME"] = str(args.lerobot_home.resolve())

    import openpi_g1_finetune as entry
    import openpi_g1_finetune_pyav as pyav
    from openpi_g1_finetune_pyav_repack_prompt import _add_g1_repack_transform
    from openpi_g1_finetune_ready import _validate_batch
    from openpi_g1_finetune_train import _register_openpi_train_module

    pyav._force_pyav()
    _register_openpi_train_module()
    _add_g1_repack_transform()

    base_args = argparse.Namespace(
        command="train",
        lerobot_home=args.lerobot_home.resolve(),
        repo_id=args.repo_id,
        assets_base_dir=args.assets_base_dir.resolve(),
        checkpoint_base_dir=checkpoint_dir.parents[1],
        exp_name=checkpoint_dir.name,
        prompt=args.prompt,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        num_train_steps=args.target_total_steps,
        max_stats_frames=None,
        overwrite=False,
    )
    train_config = entry._g1._make_config(base_args)
    train_config = dataclasses.replace(
        train_config,
        resume=True,
        overwrite=False,
        num_train_steps=args.target_total_steps,
        save_interval=args.save_interval,
        # Preserve all existing checkpoints, including the non-periodic 29999
        # checkpoint, when Orbax applies its retention policy.
        keep_period=1,
        wandb_enabled=False,
    )

    print(
        "RESUME_CONFIG_OK "
        f"checkpoint_dir={checkpoint_dir} latest_checkpoint={latest_step} "
        f"restored_completed_steps~={latest_step + 1} target_total_steps={args.target_total_steps} "
        f"additional_steps~={args.target_total_steps - (latest_step + 1)} batch_size={args.batch_size} "
        "jax_preallocate=false"
    )
    _validate_batch(train_config)

    from openpi.training import train

    train.main(train_config)


if __name__ == "__main__":
    main()
