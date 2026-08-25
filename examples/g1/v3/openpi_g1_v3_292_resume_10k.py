#!/usr/bin/env python3
"""True-resume the G1 pi0.5 v3 run on the new g1_pick_up_tube_left_v3_292 dataset.

Source checkpoint : 29000 of pi05_g1_pick_up_tube_left_v3/g1-pick-up-tube-left-v3
Target experiment  : pi05_g1_pick_up_tube_left_v3/g1-pick-up-tube-left-v3-292-finetune
                     (NEW directory; 29000 was copied here, source untouched)
Train config       : resume=True (preserves AdamW moments, EMA params, step counter)
Dataset            : local/g1_pick_up_tube_left_v3_292 (with new norm_stats.json)
Target steps       : 39_000 (10_000 more optimizer steps from step 29_000)

Hard guarantees
---------------
* Never modifies source 29000 / source data files / source norm_stats.
* Never overwrites existing checkpoints (CheckpointManager.create=False).
* Never enables wandb.
* Bails out cleanly if any path or pre-condition is wrong.
"""

from __future__ import annotations

import argparse
import dataclasses
import os
from pathlib import Path
import sys

# Make the sibling config + openpi_g1_v3_train importable.
_THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_THIS_DIR))

import g1_v3_292_resume_10k_config as defaults  # noqa: E402
import openpi_g1_v3_train as v3_entry  # noqa: E402

# ---------------------------------------------------------------------------
# CLI parsing
# ---------------------------------------------------------------------------


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lerobot-home", type=Path, default=defaults.LEROBOT_HOME)
    parser.add_argument("--checkpoint-dir", type=Path, default=defaults.CHECKPOINT_DIR)
    parser.add_argument("--assets-base-dir", type=Path, default=defaults.ASSETS_BASE_DIR)
    parser.add_argument(
        "--checkpoint-base-dir",
        type=Path,
        default=defaults.CHECKPOINT_BASE_DIR,
    )
    parser.add_argument("--exp-name", default=defaults.EXPERIMENT_NAME)
    parser.add_argument("--repo-id", default=defaults.REPO_ID)
    parser.add_argument("--target-total-steps", type=int, default=defaults.TARGET_TOTAL_STEPS)
    parser.add_argument("--batch-size", type=int, default=defaults.BATCH_SIZE)
    parser.add_argument("--num-workers", type=int, default=defaults.NUM_WORKERS)
    parser.add_argument("--save-interval", type=int, default=defaults.SAVE_INTERVAL)
    parser.add_argument("--keep-period", type=int, default=defaults.KEEP_PERIOD)
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Path validation
# ---------------------------------------------------------------------------


def _checkpoint_steps(checkpoint_dir: Path) -> list[int]:
    return sorted(int(path.name) for path in checkpoint_dir.iterdir() if path.is_dir() and path.name.isdigit())


def _validate_paths(args: argparse.Namespace) -> tuple[Path, int]:
    """Validate all pre-conditions for true-resume. Bail with clear errors."""
    checkpoint_dir = args.checkpoint_dir.resolve()
    source_dir = (
        args.checkpoint_base_dir.resolve()
        / defaults.CONFIG_NAME
        / defaults.SOURCE_EXPERIMENT_NAME
        / str(defaults.SOURCE_CHECKPOINT_STEP)
    )

    # 1. New experiment dir must exist with the copied source step.
    if not checkpoint_dir.is_dir():
        raise FileNotFoundError(f"Target checkpoint dir does not exist (must be pre-populated): {checkpoint_dir}")
    step_dir = checkpoint_dir / str(defaults.SOURCE_CHECKPOINT_STEP)
    if not step_dir.is_dir():
        raise FileNotFoundError(
            f"Source step dir missing in target experiment: {step_dir}. Did the cp -a from the source succeed?"
        )
    for item in ("_CHECKPOINT_METADATA", "params", "train_state"):
        if not (step_dir / item).exists():
            raise FileNotFoundError(f"Required item missing in source step copy: {step_dir / item}")

    # 2. Source 29000 must still be intact (safety check: ensure no copy moved source).
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Source 29000 no longer exists at {source_dir}")
    for item in ("_CHECKPOINT_METADATA", "params", "train_state"):
        if not (source_dir / item).exists():
            raise FileNotFoundError(f"Source 29000 missing {item}: {source_dir}")

    # 3. New step (39000) must NOT pre-exist (would force Orbax into a confusing state).
    if (checkpoint_dir / str(args.target_total_steps)).is_dir():
        raise FileExistsError(
            f"Target step {args.target_total_steps} already exists in {checkpoint_dir}; refusing to overwrite."
        )

    # 4. At least one numeric checkpoint must exist in the new dir.
    steps = _checkpoint_steps(checkpoint_dir)
    if not steps:
        raise FileNotFoundError(f"No numeric checkpoints in {checkpoint_dir}")
    latest = steps[-1]
    if latest + 1 >= args.target_total_steps:
        raise ValueError(f"Latest step {latest} in new dir already reached target {args.target_total_steps}")
    # 5. Dataset must exist + norm_stats must exist.
    dataset_dir = args.lerobot_home.resolve() / args.repo_id
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset dir missing: {dataset_dir}")
    norm_stats = args.assets_base_dir.resolve() / defaults.CONFIG_NAME / args.repo_id / "norm_stats.json"
    if not norm_stats.is_file():
        raise FileNotFoundError(f"norm_stats.json missing: {norm_stats}")
    return checkpoint_dir, latest


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    args = _parse_args()
    checkpoint_dir, latest_step = _validate_paths(args)

    # Memory / data env vars BEFORE the first JAX / LeRobot import.
    # NOTE: do NOT pop MEM_FRACTION here — resume restore reads 37.5 GiB of
    # train_state into GPU; with the default 0.75 cap the first ptrain_step OOMs.
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.95")
    os.environ["HF_LEROBOT_HOME"] = str(args.lerobot_home.resolve())

    # v3 train pipeline uses a v3.0 layout, so we must monkey-patch
    # ``create_torch_dataset`` BEFORE invoking _make_config (which references
    # the data loader indirectly).
    v3_entry._install_v3_create_torch_dataset()

    # Build a base_args matching the v3 entry's interface. Note that
    # ``_make_config`` overrides some fields (assets_base_dir / exp_name etc.)
    # with what we pass here.
    base_args = argparse.Namespace(
        command="train",
        lerobot_home=args.lerobot_home.resolve(),
        repo_id=args.repo_id,
        assets_base_dir=args.assets_base_dir.resolve(),
        checkpoint_base_dir=args.checkpoint_base_dir.resolve(),
        exp_name=args.exp_name,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        num_train_steps=args.target_total_steps,
        max_stats_frames=None,
        overwrite=False,
    )
    train_config = v3_entry._make_config(base_args)

    # Override for true-resume into the new dir.
    # checkpoint_dir should now be <checkpoint_base_dir>/<name>/<exp_name>
    expected_ckpt_dir = args.checkpoint_base_dir.resolve() / defaults.CONFIG_NAME / args.exp_name
    if str(train_config.checkpoint_dir) != str(expected_ckpt_dir):
        raise RuntimeError(
            f"TrainConfig.checkpoint_dir={train_config.checkpoint_dir} does not match expected {expected_ckpt_dir}"
        )

    train_config = dataclasses.replace(
        train_config,
        resume=True,
        overwrite=False,
        num_train_steps=args.target_total_steps,
        save_interval=args.save_interval,
        keep_period=args.keep_period,
        wandb_enabled=False,
    )

    print(
        "RESUME_CONFIG_OK "
        f"checkpoint_dir={train_config.checkpoint_dir} "
        f"latest_checkpoint={latest_step} "
        f"restored_completed_steps~={latest_step + 1} "
        f"target_total_steps={args.target_total_steps} "
        f"additional_steps~={args.target_total_steps - (latest_step + 1)} "
        f"batch_size={args.batch_size} save_interval={args.save_interval} "
        f"keep_period={args.keep_period} wandb=off "
        f"resume=True"
    )

    # Hand off to OpenPI's train pipeline (with our v3 dataset monkey-patch
    # installed above).
    v3_entry._run_train_script(train_config)


if __name__ == "__main__":
    main()
