#!/usr/bin/env python3
"""Train 10k new steps from the G1 checkpoint's learned 30k parameters.

Unlike a true resume, this loads only the inference/EMA parameter checkpoint.
AdamW moments, EMA tracking, and the local step counter start fresh. This avoids
the pathological full train-state Orbax restore while retaining the learned
model weights and the original schedule's terminal learning rate.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
from pathlib import Path

import g1_continue_10k_from_params_config as defaults


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lerobot-home", type=Path, default=defaults.LEROBOT_HOME)
    parser.add_argument("--checkpoint-dir", type=Path, default=defaults.SOURCE_EXPERIMENT_DIR)
    parser.add_argument("--assets-base-dir", type=Path, default=defaults.ASSETS_BASE_DIR)
    parser.add_argument("--checkpoint-base-dir", type=Path, default=defaults.CHECKPOINT_BASE_DIR)
    parser.add_argument("--output-exp-name", default=defaults.OUTPUT_EXPERIMENT_NAME)
    parser.add_argument("--repo-id", default=defaults.REPO_ID)
    parser.add_argument("--prompt", default=defaults.PROMPT)
    parser.add_argument("--target-total-steps", type=int, default=defaults.NUM_TRAIN_STEPS)
    parser.add_argument("--batch-size", type=int, default=defaults.BATCH_SIZE)
    parser.add_argument("--num-workers", type=int, default=defaults.NUM_WORKERS)
    parser.add_argument("--save-interval", type=int, default=defaults.SAVE_INTERVAL)
    parser.add_argument(
        "--memory-diagnostic",
        action="store_true",
        help="Run exactly one step, report JAX allocator statistics, and skip checkpoint saving.",
    )
    args = parser.parse_args()
    if args.target_total_steps <= 0 or args.batch_size <= 0 or args.save_interval <= 0:
        raise ValueError("Training steps, batch size, and save interval must be positive")
    if args.num_workers < 0:
        raise ValueError("Number of workers cannot be negative")
    if args.memory_diagnostic and args.target_total_steps != 1:
        raise ValueError("Memory diagnostic mode requires --target-total-steps 1")
    return args


def _validate_paths(args: argparse.Namespace) -> tuple[Path, Path]:
    source_experiment_dir = args.checkpoint_dir.resolve()
    source_params_dir = source_experiment_dir / str(defaults.SOURCE_CHECKPOINT_STEP) / "params"
    for item in ("_METADATA", "manifest.ocdbt"):
        if not (source_params_dir / item).is_file():
            raise FileNotFoundError(f"Source parameter-checkpoint item not found: {source_params_dir / item}")

    dataset_dir = args.lerobot_home.resolve() / args.repo_id
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"LeRobot dataset not found: {dataset_dir}")
    norm_stats = args.assets_base_dir.resolve() / defaults.CONFIG_NAME / args.repo_id / "norm_stats.json"
    if not norm_stats.is_file():
        raise FileNotFoundError(f"Normalization statistics not found: {norm_stats}")

    output_experiment_dir = args.checkpoint_base_dir.resolve() / defaults.CONFIG_NAME / args.output_exp_name
    if output_experiment_dir.exists():
        raise FileExistsError(
            f"Output experiment already exists: {output_experiment_dir}. "
            "Choose a new --output-exp-name; this script never overwrites checkpoints."
        )
    return source_params_dir, output_experiment_dir


def main() -> None:
    args = _parse_args()
    source_params_dir, output_experiment_dir = _validate_paths(args)

    # Set a safe default before the first JAX import, while preserving allocator
    # controls supplied by the monitored parent process.
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ["HF_LEROBOT_HOME"] = str(args.lerobot_home.resolve())

    import openpi_g1_finetune as entry
    import openpi_g1_finetune_pyav as pyav
    from openpi_g1_finetune_pyav_repack_prompt import _add_g1_repack_transform
    from openpi_g1_finetune_ready import _validate_batch
    from openpi_g1_finetune_train import _register_openpi_train_module

    import openpi.training.optimizer as optimizer
    import openpi.training.weight_loaders as weight_loaders

    pyav._force_pyav()
    _register_openpi_train_module()
    _add_g1_repack_transform()

    base_args = argparse.Namespace(
        command="train",
        lerobot_home=args.lerobot_home.resolve(),
        repo_id=args.repo_id,
        assets_base_dir=args.assets_base_dir.resolve(),
        checkpoint_base_dir=args.checkpoint_base_dir.resolve(),
        exp_name=args.output_exp_name,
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
        weight_loader=weight_loaders.CheckpointWeightLoader(str(source_params_dir)),
        lr_schedule=optimizer.CosineDecaySchedule(
            warmup_steps=0,
            peak_lr=defaults.LEARNING_RATE,
            decay_steps=args.target_total_steps,
            decay_lr=defaults.LEARNING_RATE,
        ),
        resume=False,
        overwrite=False,
        num_train_steps=args.target_total_steps,
        save_interval=args.save_interval,
        keep_period=args.save_interval,
        wandb_enabled=False,
    )

    if train_config.checkpoint_dir != output_experiment_dir:
        raise RuntimeError(
            f"Unexpected output directory: config={train_config.checkpoint_dir}, expected={output_experiment_dir}"
        )
    print(
        "PARAMS_CONTINUATION_CONFIG_OK "
        f"source_params={source_params_dir} output_dir={output_experiment_dir} "
        f"train_steps={args.target_total_steps} batch_size={args.batch_size} "
        f"learning_rate={defaults.LEARNING_RATE} fresh_optimizer=true fresh_ema=true "
        "checkpoint_mode=params_and_assets_only "
        f"jax_preallocate={os.environ['XLA_PYTHON_CLIENT_PREALLOCATE']} "
        f"jax_memory_fraction={os.environ.get('XLA_PYTHON_CLIENT_MEM_FRACTION', 'default')}"
    )
    _validate_batch(train_config)

    from openpi.training import checkpoints
    from openpi.training import train

    def save_params_only(_checkpoint_manager, state, data_loader, step):
        params = state.ema_params if state.ema_params is not None else state.params
        final_directory = output_experiment_dir / str(step)
        temporary_directory = output_experiment_dir / f"{step}.params-only-tmp"
        if final_directory.exists() or temporary_directory.exists():
            raise FileExistsError(f"Checkpoint destination already exists: {final_directory} or {temporary_directory}")

        temporary_directory.mkdir(parents=True)
        with checkpoints.ocp.PyTreeCheckpointer() as checkpointer:
            checkpointer.save(
                temporary_directory / "params",
                {"params": params},
            )

        data_config = data_loader.data_config()
        if data_config.norm_stats is not None and data_config.asset_id is not None:
            checkpoints._normalize.save(
                temporary_directory / "assets" / data_config.asset_id,
                data_config.norm_stats,
            )
        (temporary_directory / "params_only_checkpoint.json").write_text(
            json.dumps(
                {
                    "step": int(step),
                    "contains": ["ema_params", "assets"],
                    "optimizer_state_saved": False,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        temporary_directory.rename(final_directory)
        print(f"PARAMS_ONLY_CHECKPOINT_SAVED step={step} directory={final_directory}", flush=True)

    if not args.memory_diagnostic:
        original_save_state = checkpoints.save_state
        checkpoints.save_state = save_params_only
        try:
            train.main(train_config)
        finally:
            checkpoints.save_state = original_save_state
        return

    class MemoryDiagnosticCompleteError(Exception):
        pass

    original_save_state = checkpoints.save_state

    def report_memory_before_save(_checkpoint_manager, state, _data_loader, step):
        import jax

        jax.block_until_ready(state)
        report = {"step": int(step), "devices": []}
        for device in jax.local_devices():
            raw_stats = device.memory_stats() or {}
            stats = {}
            for key, value in raw_stats.items():
                try:
                    stats[key] = int(value)
                except (TypeError, ValueError):
                    continue
            gib_stats = {f"{key}_gib": value / 2**30 for key, value in stats.items() if "bytes" in key}
            report["devices"].append(
                {
                    "id": int(device.id),
                    "platform": device.platform,
                    "stats": stats,
                    "gib": gib_stats,
                }
            )
        print(f"JAX_MEMORY_STATS={json.dumps(report, sort_keys=True)}", flush=True)
        raise MemoryDiagnosticCompleteError

    checkpoints.save_state = report_memory_before_save
    try:
        train.main(train_config)
    except MemoryDiagnosticCompleteError:
        print("MEMORY_DIAGNOSTIC_COMPLETE", flush=True)
    finally:
        checkpoints.save_state = original_save_state


if __name__ == "__main__":
    main()
