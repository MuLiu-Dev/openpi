#!/usr/bin/env python3
"""G1/OpenPI pi0.5 fine-tuning entry point for the left-arm tube-pick task.

Run this inside an OpenPI checkout after setting ``--lerobot-home`` to the
directory that contains the converted ``local/g1_pick_up_tube_left_v21`` data.
The ``validate`` command computes temporary normalization statistics on a small
sample, then executes a real one-step training run.  Before a longer run,
execute ``compute-stats`` without ``--max-stats-frames`` to compute full-data
statistics.
"""

from __future__ import annotations

import argparse
import dataclasses
import os
from pathlib import Path
import runpy

import einops
import numpy as np

DEFAULT_REPO_ID = "local/g1_pick_up_tube_left_v21"
DEFAULT_CONFIG_NAME = "pi05_g1_pick_up_tube_left"
DEFAULT_PROMPT = "pick up the test tube with the left hand"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("compute-stats", "validate", "train"))
    parser.add_argument("--lerobot-home", type=Path, required=True)
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--assets-base-dir", type=Path, default=Path("./assets"))
    parser.add_argument("--checkpoint-base-dir", type=Path, default=Path("./checkpoints"))
    parser.add_argument("--exp-name", default="g1-pick-up-tube-left")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--num-train-steps", type=int, default=30_000)
    parser.add_argument("--max-stats-frames", type=int)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1 or args.num_workers < 0 or args.num_train_steps < 1:
        raise ValueError("Batch size and train steps must be positive; workers cannot be negative")
    if args.max_stats_frames is not None and args.max_stats_frames < args.batch_size:
        raise ValueError("--max-stats-frames must be at least one batch")
    return args


def _to_hwc(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = np.clip(image * 255, 0, 255).astype(np.uint8)
    if image.ndim != 3 or image.shape[0] not in (1, 3, 4):
        raise ValueError(f"Expected a CHW camera image, got {image.shape}")
    return einops.rearrange(image, "c h w -> h w c")


def _g1_inputs(data: dict) -> dict:
    """Map G1's two LeRobot cameras to OpenPI's canonical camera layout."""
    input_images = data["images"]
    expected = {"head_cam", "left_gripper_cam"}
    unknown = set(input_images) - expected
    if unknown:
        raise ValueError(f"Unexpected G1 cameras: {sorted(unknown)}")
    if "head_cam" not in input_images or "left_gripper_cam" not in input_images:
        raise ValueError("Both head_cam and left_gripper_cam are required")

    head_image = _to_hwc(input_images["head_cam"])
    left_wrist_image = _to_hwc(input_images["left_gripper_cam"])
    if head_image.shape != left_wrist_image.shape:
        raise ValueError(f"G1 camera shapes differ: {head_image.shape} and {left_wrist_image.shape}")

    result = {
        "image": {
            "base_0_rgb": head_image,
            "left_wrist_0_rgb": left_wrist_image,
            # pi0.5 was pretrained with this camera slot; explicitly mark it absent.
            "right_wrist_0_rgb": np.zeros_like(head_image),
        },
        "image_mask": {
            "base_0_rgb": np.True_,
            "left_wrist_0_rgb": np.True_,
            "right_wrist_0_rgb": np.False_,
        },
        "state": np.asarray(data["state"], dtype=np.float32),
    }
    if "actions" in data:
        result["actions"] = np.asarray(data["actions"], dtype=np.float32)
    if "prompt" in data:
        result["prompt"] = data["prompt"]
    return result


def _g1_outputs(data: dict) -> dict:
    """Return G1's nine physical commands, omitting OpenPI's padded dimensions."""
    return {"actions": np.asarray(data["actions"][:, :9])}


def _force_pyav() -> None:
    """Use the video backend already available in the pinned LeRobot environment."""
    import lerobot.common.datasets.lerobot_dataset as lerobot_dataset

    original_init = lerobot_dataset.LeRobotDataset.__init__

    def pyav_init(self, *args, **kwargs):
        kwargs.setdefault("video_backend", "pyav")
        original_init(self, *args, **kwargs)

    lerobot_dataset.LeRobotDataset.__init__ = pyav_init


def _make_config(args: argparse.Namespace):
    from flax import nnx

    import openpi.models.pi0_config as pi0_config
    import openpi.training.config as config
    import openpi.training.optimizer as optimizer
    import openpi.training.weight_loaders as weight_loaders
    import openpi.transforms as transforms

    model = pi0_config.Pi0Config(pi05=True)
    repack = transforms.Group(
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
    return config.TrainConfig(
        name=DEFAULT_CONFIG_NAME,
        exp_name=args.exp_name,
        model=model,
        data=config.SimpleDataConfig(
            repo_id=args.repo_id,
            data_transforms=lambda _model: transforms.Group(
                inputs=[_g1_inputs],
                outputs=[_g1_outputs],
            ),
            base_config=config.DataConfig(
                repack_transforms=repack,
                prompt_from_task=True,
                action_sequence_keys=("action",),
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        lr_schedule=optimizer.CosineDecaySchedule(
            warmup_steps=1_000,
            peak_lr=5e-5,
            decay_steps=30_000,
            decay_lr=5e-6,
        ),
        optimizer=optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        assets_base_dir=str(args.assets_base_dir),
        checkpoint_base_dir=str(args.checkpoint_base_dir),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        num_train_steps=args.num_train_steps,
        log_interval=1,
        save_interval=1_000,
        keep_period=5_000,
        overwrite=args.overwrite,
        wandb_enabled=False,
        freeze_filter=nnx.Nothing,
    )


def _compute_norm_stats(train_config, max_frames: int | None) -> Path:
    """Compute the state/action statistics using OpenPI's own stats implementation."""
    import tqdm

    import openpi.shared.normalize as normalize
    import openpi.training.data_loader as data_loader

    # ``compute_norm_stats.py`` is a script rather than an importable package module,
    # so keep its tiny data-loader wrapper here.  It deliberately applies exactly the
    # pre-normalization transforms used during training.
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


class _RemoveStrings:
    def __call__(self, data: dict) -> dict:
        return {key: value for key, value in data.items() if not np.issubdtype(np.asarray(value).dtype, np.str_)}


def _validate_norm_stats(train_config) -> None:
    """Load one complete, normalized OpenPI batch before expensive model initialization."""
    import openpi.training.data_loader as data_loader

    loader = data_loader.create_data_loader(
        train_config,
        sharding=None,
        shuffle=False,
        num_batches=1,
        framework="pytorch",
    )
    observation, actions = next(iter(loader))
    print(
        "BATCH_OK "
        f"state={tuple(observation.state.shape)} actions={tuple(actions.shape)} "
        f"images={{{', '.join(f'{key}:{tuple(value.shape)}' for key, value in observation.images.items())}}}"
    )


def _run_train_script(train_config) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    train_module = runpy.run_path(str(repo_root / "scripts" / "train.py"), run_name="_g1_train_main")
    train_module["main"](train_config)


def main() -> None:
    args = _parse_args()
    args.lerobot_home = args.lerobot_home.resolve()
    expected_dataset_root = args.lerobot_home / args.repo_id
    if not expected_dataset_root.is_dir():
        raise FileNotFoundError(f"LeRobot dataset not found: {expected_dataset_root}")
    # LeRobot reads this at import time, so set it before importing any OpenPI module.
    os.environ["HF_LEROBOT_HOME"] = str(args.lerobot_home)
    _force_pyav()

    train_config = _make_config(args)
    if args.command == "compute-stats":
        _compute_norm_stats(train_config, args.max_stats_frames)
        return

    if args.command == "validate":
        validation_frames = args.max_stats_frames or max(args.batch_size * 128, 512)
        _compute_norm_stats(train_config, validation_frames)
        train_config = _make_config(args)
        _validate_norm_stats(train_config)
        # A real optimizer step verifies checkpoint loading, model compilation, forward,
        # backward, and checkpoint writing.  A distinct name keeps it isolated.
        validation_config = dataclasses.replace(
            train_config,
            exp_name=f"{args.exp_name}-validation",
            num_train_steps=1,
            batch_size=1,
            num_workers=min(args.num_workers, 1),
            overwrite=args.overwrite,
        )
        _run_train_script(validation_config)
        print("TRAIN_VALIDATION_OK steps=1")
        return

    _validate_norm_stats(train_config)
    _run_train_script(train_config)


if __name__ == "__main__":
    main()
