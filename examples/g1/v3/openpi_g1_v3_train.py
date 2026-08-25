#!/usr/bin/env python3
"""G1/OpenPI pi0.5 fine-tuning entry point for the v3 LeRobot G1 tube-pick dataset.

This script is intentionally an isolated counterpart to the v2.1
``examples/g1/openpi_g1_train.py``.  It reuses OpenPI's training pipeline
unchanged but wires the new ``v3_adapter.V3LeRobotDataset`` in via a tiny
monkey-patch of ``openpi.training.data_loader.create_torch_dataset``.

Key behaviour:

* Default ``--repo-id`` is ``local/g1_pick_up_tube_left_v3`` (lives under
  ``$HF_LEROBOT_HOME/local/g1_pick_up_tube_left_v3``).
* 16-D state/action are kept verbatim and padded to the model's 32-D by
  the standard ``PadStatesAndActions`` model transform.
* Three AV1 cameras are mapped onto the model's three slots:
    head            -> base_0_rgb
    left_wrist      -> left_wrist_0_rgb
    right_wrist     -> right_wrist_0_rgb
* The prompt is sourced from ``meta/tasks.parquet`` via
  ``PromptFromLeRobotTask`` (i.e. ``prompt_from_task=True``).
* No package / dependency installation.  No modification of the v2.1
  files.  No modification of ``pyproject.toml`` or ``uv.lock``.
"""

from __future__ import annotations

import argparse
import dataclasses
import os
from pathlib import Path

import einops
import numpy as np

# -- Defaults -----------------------------------------------------------------

DEFAULT_REPO_ID = "local/g1_pick_up_tube_left_v3"
DEFAULT_CONFIG_NAME = "pi05_g1_pick_up_tube_left_v3"
STATE_DIM = 16
ACTION_DIM = 16
NUM_CAMERAS = 3
CAMERA_KEYS = ("head", "left_wrist", "right_wrist")
MODEL_IMAGE_KEYS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")


def _default_lerobot_home() -> Path:
    configured = os.environ.get("HF_LEROBOT_HOME")
    return Path(configured).expanduser() if configured else Path("./data/lerobot")


# -- Argument parsing ---------------------------------------------------------


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("compute-stats", "validate", "train"))
    parser.add_argument(
        "--lerobot-home",
        type=Path,
        default=_default_lerobot_home(),
        help="Root that contains the ``local/g1_pick_up_tube_left_v3`` directory.",
    )
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--assets-base-dir", type=Path, default=Path("./assets"))
    parser.add_argument("--checkpoint-base-dir", type=Path, default=Path("./checkpoints"))
    parser.add_argument("--exp-name", default="g1-pick-up-tube-left-v3")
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


# -- Camera / image mapping ---------------------------------------------------


def _to_hwc(image: np.ndarray) -> np.ndarray:
    """Pass through HWC uint8 images; transpose CHW floats if needed.

    The v3 adapter decodes via PyAV which returns ``(H, W, 3)`` uint8
    directly. The function only transposes a CHW image (any dtype) to HWC.
    """

    image = np.asarray(image)
    if image.ndim == 3 and image.shape[-1] in (1, 3, 4):
        return image
    if image.ndim == 3 and image.shape[0] in (1, 3, 4):
        return einops.rearrange(image, "c h w -> h w c")
    raise ValueError(f"Expected an HWC or CHW camera image, got {image.shape}")


def _g1_v3_inputs(data: dict) -> dict:
    """Map the v3 dataset's three LeRobot cameras onto the model's three slots.

    The v3 entry's repack transform already renames the adapter's flat
    ``observation.images.<key>`` keys into a nested ``images`` dict, so
    this transform consumes ``data["images"]`` and ``data["state"]``:

        data["images"]["head"]         -> base_0_rgb
        data["images"]["left_wrist"]   -> left_wrist_0_rgb
        data["images"]["right_wrist"]  -> right_wrist_0_rgb
    """

    if "images" not in data:
        raise ValueError("Repack transform did not produce an 'images' dict")
    input_images = data["images"]
    expected = set(CAMERA_KEYS)
    unknown = set(input_images) - expected
    if unknown:
        raise ValueError(f"Unexpected v3 cameras: {sorted(unknown)}")
    missing = expected - set(input_images)
    if missing:
        raise ValueError(f"v3 dataset is missing required cameras: {sorted(missing)}")

    converted: dict[str, np.ndarray] = {}
    for source_suffix, target_slot in zip(CAMERA_KEYS, MODEL_IMAGE_KEYS, strict=True):
        converted[target_slot] = _to_hwc(input_images[source_suffix])

    first_shape = converted[MODEL_IMAGE_KEYS[0]].shape
    for key, image in converted.items():
        if image.shape != first_shape:
            raise ValueError(f"v3 camera shape mismatch: {key} {image.shape} vs {first_shape}")

    result = {
        "image": converted,
        "image_mask": dict.fromkeys(MODEL_IMAGE_KEYS, np.True_),
        "state": np.asarray(data["state"], dtype=np.float32),
    }
    if "actions" in data:
        result["actions"] = np.asarray(data["actions"], dtype=np.float32)
    if "prompt" in data:
        result["prompt"] = data["prompt"]
    return result


def _g1_v3_outputs(data: dict) -> dict:
    """Return the dataset's 16 physical commands, dropping the padded suffix."""
    return {"actions": np.asarray(data["actions"][:, :ACTION_DIM])}


# -- Config builder -----------------------------------------------------------


def _make_config(args: argparse.Namespace):
    from flax import nnx

    import openpi.models.pi0_config as pi0_config
    import openpi.training.config as config
    import openpi.training.optimizer as optimizer
    import openpi.training.weight_loaders as weight_loaders
    import openpi.transforms as transforms

    model = pi0_config.Pi0Config(pi05=True)

    # Repack the v3 adapter's flat ``observation.images.<key>`` keys into a
    # nested ``images`` dict so the v2.1-style ``_g1_v3_inputs`` transform
    # can find ``data["images"]`` and ``data["state"]`` directly.
    repack_transform = transforms.Group(
        inputs=[
            transforms.RepackTransform(
                {
                    "images": {
                        "head": "observation.images.head",
                        "left_wrist": "observation.images.left_wrist",
                        "right_wrist": "observation.images.right_wrist",
                    },
                    "state": "observation.state",
                    "actions": "action",
                    "prompt": "prompt",
                }
            )
        ]
    )

    data_config = config.SimpleDataConfig(
        repo_id=args.repo_id,
        data_transforms=lambda _model: transforms.Group(
            inputs=[_g1_v3_inputs],
            outputs=[_g1_v3_outputs],
        ),
        base_config=config.DataConfig(
            prompt_from_task=True,
            action_sequence_keys=("action",),
            repack_transforms=repack_transform,
        ),
    )

    return config.TrainConfig(
        name=DEFAULT_CONFIG_NAME,
        exp_name=args.exp_name,
        model=model,
        data=data_config,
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


# -- Normalisation statistics ------------------------------------------------


class _RemoveStrings:
    def __call__(self, data: dict) -> dict:
        return {key: value for key, value in data.items() if not np.issubdtype(np.asarray(value).dtype, np.str_)}


def _compute_norm_stats(train_config, max_frames: int | None) -> Path:
    """Compute normalisation statistics with the G1 v3 transforms applied."""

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


# -- Validation ---------------------------------------------------------------


def _validate_norm_stats(train_config) -> None:
    """Build one complete, normalised batch through the full OpenPI pipeline."""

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
        f"images={{{', '.join(f'{key}:{tuple(value.shape)}' for key, value in observation.images.items())}}} "
        f"prompt_sample={tuple(observation.tokenized_prompt.shape)} "
        f"image_mask={dict(observation.image_masks)}"
    )


# -- Monkey-patch install ----------------------------------------------------


def _install_v3_create_torch_dataset() -> None:
    """Replace ``openpi.training.data_loader.create_torch_dataset`` with a v3
    variant that returns ``V3LeRobotDataset`` instead of trying to load a
    v2.1 LeRobot dataset."""

    import v3_adapter  # local module; sys.path tweak in main() makes this work.

    import openpi.training.data_loader as data_loader
    import openpi.transforms as _openpi_transforms

    def _resolve_v3_root(repo_id: str) -> Path:
        env_root = os.environ.get("HF_LEROBOT_HOME")
        if not env_root:
            raise RuntimeError("HF_LEROBOT_HOME must be set before creating a LeRobot v3 dataset")
        return Path(env_root).expanduser() / repo_id

    def _v3_create_torch_dataset(data_config, action_horizon, model_config):
        repo_id = data_config.repo_id
        if repo_id is None:
            raise ValueError("Repo ID is not set. Cannot create dataset.")
        if repo_id == "fake":
            return data_loader.FakeDataset(model_config, num_samples=1024)

        root = _resolve_v3_root(repo_id)
        dataset_meta = v3_adapter.V3DatasetMeta.from_root(repo_id, root)
        dataset = v3_adapter.V3LeRobotDataset(
            repo_id=repo_id,
            root=root,
            delta_timestamps={
                key: [t / dataset_meta.fps for t in range(action_horizon)] for key in data_config.action_sequence_keys
            },
        )
        if data_config.prompt_from_task:
            dataset = data_loader.TransformedDataset(
                dataset,
                [_openpi_transforms.PromptFromLeRobotTask(dataset_meta.tasks)],
            )
        return dataset

    data_loader.create_torch_dataset = _v3_create_torch_dataset


# -- Main ---------------------------------------------------------------------


def _run_train_script(train_config) -> None:
    """Import ``openpi/scripts/train.py`` and call its ``main`` function.

    ``scripts/`` is not exposed as a regular Python package, so we use
    ``runpy`` to load it under a synthetic module name and then call its
    ``main`` attribute.
    """

    import runpy

    repo_root = Path(__file__).resolve().parents[3]
    scripts_main = runpy.run_path(str(repo_root / "scripts" / "train.py"), run_name="_v3_train_main")
    scripts_main["main"](train_config)


def main() -> None:
    args = _parse_args()
    args.lerobot_home = args.lerobot_home.resolve()
    expected_dataset_root = args.lerobot_home / args.repo_id
    if not expected_dataset_root.is_dir():
        raise FileNotFoundError(f"LeRobot dataset not found: {expected_dataset_root}")
    # LeRobot reads this at import time, so set it before importing any OpenPI module.
    os.environ["HF_LEROBOT_HOME"] = str(args.lerobot_home)

    # Make the sibling v3_adapter importable as ``examples.g1.v3.v3_adapter``
    # when this script is run directly.
    import sys as _sys

    sys_path = str(Path(__file__).resolve().parent)
    if sys_path not in _sys.path:
        _sys.path.insert(0, sys_path)

    _install_v3_create_torch_dataset()

    train_config = _make_config(args)

    if args.command == "compute-stats":
        _compute_norm_stats(train_config, args.max_stats_frames)
        return

    if args.command == "validate":
        validation_frames = args.max_stats_frames or max(args.batch_size * 128, 512)
        _compute_norm_stats(train_config, validation_frames)
        train_config = _make_config(args)
        _validate_norm_stats(train_config)
        # A real optimizer step verifies checkpoint loading, model compilation,
        # forward, backward, and checkpoint writing. A distinct name keeps it
        # isolated from a real training run.
        validation_config = dataclasses.replace(
            train_config,
            exp_name=f"{args.exp_name}-validation",
            num_train_steps=1,
            batch_size=1,
            num_workers=min(args.num_workers, 1),
            overwrite=args.overwrite,
        )
        # Import lazily so ``compute-stats`` does not pull in JAX/torch
        # weights unless the user actually asks for a training step.
        _run_train_script(validation_config)
        print("TRAIN_VALIDATION_OK steps=1")
        return

    _validate_norm_stats(train_config)
    _run_train_script(train_config)


if __name__ == "__main__":
    main()
