#!/usr/bin/env python3
"""Compute normalization statistics or fine-tune pi0.5 on CRUZR S2 data."""

from __future__ import annotations

import argparse
import importlib.util
import os
from pathlib import Path
import sys

import einops
import numpy as np

DEFAULT_REPO_ID = "local/cruzr_s2_pick_and_place_bottle_v21"
DEFAULT_CONFIG_NAME = "pi05_cruzr_s2_pick_and_place_bottle"
DEFAULT_PROMPT = "pick up and place the bottle"
DEFAULT_BASE_CHECKPOINT = "gs://openpi-assets/checkpoints/pi05_base/params"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("compute-stats", "check-data", "train"))
    parser.add_argument("--lerobot-home", type=Path, required=True)
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--assets-base-dir", type=Path, default=Path("./assets"))
    parser.add_argument("--checkpoint-base-dir", type=Path, default=Path("./checkpoints"))
    parser.add_argument(
        "--cache-dir",
        type=Path,
        help="Writable Hugging Face cache (keep it available while training is running)",
    )
    parser.add_argument(
        "--base-checkpoint",
        default=DEFAULT_BASE_CHECKPOINT,
        help="Local params directory or a remote checkpoint URI.",
    )
    parser.add_argument("--exp-name", default="cruzr-s2-pick-place-bottle-pass95-20260819")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--num-train-steps", type=int, default=30_000)
    parser.add_argument("--save-interval", type=int, default=1_000)
    parser.add_argument("--log-interval", type=int, default=1)
    parser.add_argument("--max-stats-frames", type=int)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1 or args.num_workers < 0 or args.num_train_steps < 1:
        parser.error("batch size and train steps must be positive; workers cannot be negative")
    if args.save_interval < 1 or args.log_interval < 1:
        parser.error("save and log intervals must be positive")
    if args.max_stats_frames is not None and args.max_stats_frames < args.batch_size:
        parser.error("--max-stats-frames must be at least one batch")
    if args.overwrite and args.resume:
        parser.error("--overwrite and --resume are mutually exclusive")
    return args


def _force_pyav() -> None:
    """Force the video backend available in this pinned LeRobot v2.1 environment."""
    import lerobot.common.datasets.lerobot_dataset as lerobot_dataset

    original_init = lerobot_dataset.LeRobotDataset.__init__

    def pyav_init(self, *args, **kwargs):
        kwargs.setdefault("video_backend", "pyav")
        original_init(self, *args, **kwargs)

    lerobot_dataset.LeRobotDataset.__init__ = pyav_init


def _register_train_module() -> None:
    """Expose this checkout's training script as ``openpi.training.train``."""
    train_script = Path(__file__).resolve().parents[2] / "scripts/train.py"
    spec = importlib.util.spec_from_file_location("openpi.training.train", train_script)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load OpenPI training script: {train_script}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    import openpi.training

    openpi.training.train = module


def _to_hwc(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = np.clip(image * 255, 0, 255).astype(np.uint8)
    if image.ndim != 3 or image.shape[0] not in (1, 3, 4):
        raise ValueError(f"Expected a CHW camera image, got {image.shape}")
    return einops.rearrange(image, "c h w -> h w c")


def _cruzr_inputs(data: dict) -> dict:
    """Map LeRobot fields to the three canonical pi0.5 camera slots."""
    input_images = data["images"]
    expected = {"head", "wrist_left", "wrist_right"}
    if set(input_images) != expected:
        raise ValueError(f"Expected CRUZR cameras {sorted(expected)}, got {sorted(input_images)}")
    result = {
        "image": {
            "base_0_rgb": _to_hwc(input_images["head"]),
            "left_wrist_0_rgb": _to_hwc(input_images["wrist_left"]),
            "right_wrist_0_rgb": _to_hwc(input_images["wrist_right"]),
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
        if actions.shape[-1] != 13:
            raise ValueError(f"Expected 13-dimensional right_vr13_action_v1, got {actions.shape}")
        result["actions"] = actions
    if "prompt" in data:
        result["prompt"] = data["prompt"]
    return result


def _cruzr_outputs(data: dict) -> dict:
    """Remove OpenPI padding while retaining all 13 VR-command dimensions."""
    return {"actions": np.asarray(data["actions"][:, :13])}


def _make_config(args: argparse.Namespace):
    from flax import nnx

    import openpi.models.pi0_config as pi0_config
    import openpi.training.config as config
    import openpi.training.optimizer as optimizer
    import openpi.training.weight_loaders as weight_loaders
    import openpi.transforms as transforms

    repack = transforms.Group(
        inputs=[
            transforms.RepackTransform(
                {
                    "images": {
                        "head": "observation.images.head",
                        "wrist_left": "observation.images.wrist_left",
                        "wrist_right": "observation.images.wrist_right",
                    },
                    "state": "observation.state",
                    "actions": "action",
                    "prompt": "prompt",
                }
            )
        ]
    )
    model = pi0_config.Pi0Config(pi05=True)
    return config.TrainConfig(
        name=DEFAULT_CONFIG_NAME,
        exp_name=args.exp_name,
        model=model,
        data=config.SimpleDataConfig(
            repo_id=args.repo_id,
            data_transforms=lambda _model: transforms.Group(
                inputs=[_cruzr_inputs],
                outputs=[_cruzr_outputs],
            ),
            model_transforms=lambda model_config: config.ModelTransformFactory(default_prompt=args.prompt)(
                model_config
            ),
            base_config=config.DataConfig(
                repack_transforms=repack,
                prompt_from_task=True,
                action_sequence_keys=("action",),
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(args.base_checkpoint),
        lr_schedule=optimizer.CosineDecaySchedule(
            warmup_steps=min(1_000, max(1, args.num_train_steps // 10)),
            peak_lr=5e-5,
            decay_steps=args.num_train_steps,
            decay_lr=5e-6,
        ),
        optimizer=optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        assets_base_dir=str(args.assets_base_dir.resolve()),
        checkpoint_base_dir=str(args.checkpoint_base_dir.resolve()),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        num_train_steps=args.num_train_steps,
        log_interval=args.log_interval,
        save_interval=args.save_interval,
        keep_period=5_000,
        checkpoint_save_concurrent_gb=8,
        overwrite=args.overwrite,
        resume=args.resume,
        wandb_enabled=False,
        freeze_filter=nnx.Nothing,
        policy_metadata={
            "robot_type": "cruzr_s2",
            "state_schema": "22 canonical joints + left/right measured gripper position",
            "action_schema": "right_vr13_action_v1 (VR command, not direct robot joint targets)",
        },
    )


class _RemoveStrings:
    def __call__(self, data: dict) -> dict:
        return {key: value for key, value in data.items() if not np.issubdtype(np.asarray(value).dtype, np.str_)}


def _compute_norm_stats(train_config, max_frames: int | None) -> Path:
    import tqdm

    import openpi.shared.normalize as normalize
    import openpi.training.data_loader as data_loader

    data_config = train_config.data.create(train_config.assets_dirs, train_config.model)
    dataset = data_loader.create_torch_dataset(data_config, train_config.model.action_horizon, train_config.model)
    dataset = data_loader.TransformedDataset(
        dataset,
        [
            *data_config.repack_transforms.inputs,
            *data_config.data_transforms.inputs,
            _RemoveStrings(),
        ],
    )
    frame_limit = len(dataset) if max_frames is None else min(max_frames, len(dataset))
    num_batches = frame_limit // train_config.batch_size
    if num_batches < 1:
        raise ValueError("Not enough frames for one normalization batch")
    loader = data_loader.TorchDataLoader(
        dataset,
        local_batch_size=train_config.batch_size,
        num_workers=train_config.num_workers,
        shuffle=max_frames is not None and max_frames < len(dataset),
        num_batches=num_batches,
    )
    stats = {key: normalize.RunningStats() for key in ("state", "actions")}
    for batch in tqdm.tqdm(loader, total=num_batches, desc="Computing normalization stats"):
        for key, running_stats in stats.items():
            running_stats.update(np.asarray(batch[key]))
    output_path = train_config.assets_dirs / data_config.repo_id
    normalize.save(output_path, {key: value.get_statistics() for key, value in stats.items()})
    print(f"NORM_STATS_OK path={output_path} batches={num_batches} frames={num_batches * train_config.batch_size}")
    return output_path


def _check_data(train_config) -> None:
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
    if tuple(observation.state.shape) != (train_config.batch_size, 32):
        raise ValueError(f"Unexpected padded state shape: {observation.state.shape}")
    if tuple(actions.shape) != (train_config.batch_size, train_config.model.action_horizon, 32):
        raise ValueError(f"Unexpected padded action shape: {actions.shape}")
    print(f"BATCH_OK state={tuple(observation.state.shape)} actions={tuple(actions.shape)} images={{{image_shapes}}}")


def main() -> None:
    args = _parse_args()
    args.lerobot_home = args.lerobot_home.resolve()
    args.cache_dir = (
        args.cache_dir.resolve()
        if args.cache_dir is not None
        else args.lerobot_home.parent / ".cache" / DEFAULT_CONFIG_NAME
    )
    dataset_root = args.lerobot_home / args.repo_id
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"LeRobot dataset not found: {dataset_root}")
    if "://" not in args.base_checkpoint:
        args.base_checkpoint = str(Path(args.base_checkpoint).expanduser().resolve())
        if not Path(args.base_checkpoint).is_dir():
            raise FileNotFoundError(f"pi0.5 base checkpoint not found: {args.base_checkpoint}")
    os.environ["HF_HOME"] = str(args.cache_dir)
    os.environ["HF_DATASETS_CACHE"] = str(args.cache_dir / "datasets")
    os.environ["HF_LEROBOT_HOME"] = str(args.lerobot_home)
    _force_pyav()
    train_config = _make_config(args)
    print(
        f"CRUZR_PI05_CONFIG_OK repo_id={args.repo_id} batch_size={args.batch_size} "
        f"steps={args.num_train_steps} action_horizon={train_config.model.action_horizon} "
        f"checkpoint_save_concurrent_gb={train_config.checkpoint_save_concurrent_gb} "
        f"base_checkpoint={args.base_checkpoint}"
    )

    if args.command == "compute-stats":
        _compute_norm_stats(train_config, args.max_stats_frames)
        return
    _check_data(train_config)
    if args.command == "check-data":
        return

    _register_train_module()
    from openpi.training import train

    train.main(train_config)


if __name__ == "__main__":
    main()
