#!/usr/bin/env python3
"""Convert G1 MotrixSim raw episodes into an OpenPI-compatible LeRobot v2.1 dataset.

This converter is intentionally self-contained so it can run inside OpenPI's
environment, which pins LeRobot v2.1.  It never modifies the raw recordings.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil

import cv2
import numpy as np

RAW_SCHEMA_VERSION = "g1_motrix_raw_v1"


def _slug(value: str) -> str:
    cleaned = "".join(char if char.isalnum() or char in "-_" else "_" for char in value.strip())
    return cleaned.strip("_") or "camera"


def _load_metadata(episode_dir: Path) -> dict:
    metadata_path = episode_dir / "metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Missing raw metadata: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("schema_version") != RAW_SCHEMA_VERSION:
        raise ValueError(f"Unsupported schema in {episode_dir}: {metadata.get('schema_version')}")
    return metadata


def _discover_episodes(raw_root: Path, max_episodes: int | None) -> list[tuple[Path, dict]]:
    episodes = [
        (path, _load_metadata(path))
        for path in sorted(raw_root.iterdir())
        if path.is_dir() and not path.name.startswith(".")
    ]
    if not episodes:
        raise RuntimeError(f"No completed raw episodes found under {raw_root}")
    return episodes if max_episodes is None else episodes[:max_episodes]


def _video_path(episode_dir: Path, camera_name: str) -> Path:
    return episode_dir / "videos" / f"{_slug(camera_name)}.mp4"


def _read_rgb(capture: cv2.VideoCapture, path: Path, frame_index: int) -> np.ndarray:
    ok, bgr = capture.read()
    if not ok or bgr is None:
        raise RuntimeError(f"Failed to read {path} at frame {frame_index}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _validate_episodes(episodes: list[tuple[Path, dict]]) -> None:
    reference = episodes[0][1]
    for episode_dir, metadata in episodes[1:]:
        for key in ("fps", "joint_names", "controlled_joint_names", "cameras"):
            if metadata.get(key) != reference.get(key):
                raise ValueError(f"Episode {episode_dir} has incompatible {key}")


def _resize_rgb(image: np.ndarray, height: int, width: int) -> np.ndarray:
    if image.shape[:2] == (height, width):
        return image
    shrinking = image.shape[0] >= height and image.shape[1] >= width
    interpolation = cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR
    return cv2.resize(image, (width, height), interpolation=interpolation)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--repo-id", required=True, help="Namespace/name, e.g. local/g1_pick_up_tube_left")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-episodes", type=int)
    parser.add_argument("--target-width", type=int, default=640)
    parser.add_argument("--target-height", type=int, default=480)
    args = parser.parse_args()

    if "/" not in args.repo_id:
        raise ValueError("--repo-id must contain a namespace, e.g. local/g1_pick_up_tube_left")
    if args.max_episodes is not None and args.max_episodes < 1:
        raise ValueError("--max-episodes must be positive")
    if args.target_width < 1 or args.target_height < 1:
        raise ValueError("Target dimensions must be positive")
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {args.output}")

    partial_output = args.output.parent / f".{args.output.name}.partial"
    if partial_output.exists():
        raise FileExistsError(f"Refusing to remove a pre-existing partial output: {partial_output}")

    episodes = _discover_episodes(args.raw_root, args.max_episodes)
    _validate_episodes(episodes)
    reference = episodes[0][1]
    fps_float = float(reference["fps"])
    fps = round(fps_float)
    if not np.isclose(fps_float, fps):
        raise ValueError(f"LeRobot v2.1 requires integral FPS; source FPS is {fps_float}")

    joint_names = list(reference["joint_names"])
    action_names = [name for name in reference["controlled_joint_names"] if name.startswith("left_")]
    expected_action_names = [
        "left_Joint1_1",
        "left_Joint2_1",
        "left_shoulder_pitch_joint",
        "left_shoulder_roll_joint",
        "left_shoulder_yaw_joint",
        "left_elbow_joint",
        "left_wrist_roll_joint",
        "left_wrist_pitch_joint",
        "left_wrist_yaw_joint",
    ]
    if action_names != expected_action_names:
        raise ValueError(f"Unexpected left-arm joint order: {action_names}")
    action_indices = np.asarray([joint_names.index(name) for name in action_names], dtype=np.int64)

    camera_names = ("head_cam", "left_gripper_cam")
    missing_cameras = sorted(set(camera_names) - set(reference["cameras"]))
    if missing_cameras:
        raise ValueError(f"Raw data does not contain policy cameras: {missing_cameras}")
    for camera_name in camera_names:
        if not _video_path(episodes[0][0], camera_name).is_file():
            raise FileNotFoundError(_video_path(episodes[0][0], camera_name))

    print(f"episodes={len(episodes)} fps={fps}")
    print(f"state_action_joints({len(action_names)})={action_names}")
    print(f"cameras={list(camera_names)} target_resolution={args.target_width}x{args.target_height}")

    features = {
        "observation.state": {
            "dtype": "float32",
            "shape": (len(action_names),),
            "names": {"motors": action_names},
        },
        "action": {
            "dtype": "float32",
            "shape": (len(action_names),),
            "names": {"motors": action_names},
        },
        **{
            f"observation.images.{camera_name}": {
                "dtype": "video",
                "shape": (args.target_height, args.target_width, 3),
                "names": ["height", "width", "channel"],
            }
            for camera_name in camera_names
        },
    }

    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

    partial_output.parent.mkdir(parents=True, exist_ok=True)
    dataset = LeRobotDataset.create(
        repo_id=args.repo_id,
        root=partial_output,
        fps=fps,
        robot_type="unitree_g1_fixed_base_motrixsim_left_arm",
        features=features,
        use_videos=True,
        image_writer_threads=len(camera_names),
        video_backend="pyav",
    )

    expected_frames = 0
    published = False
    try:
        for episode_number, (episode_dir, metadata) in enumerate(episodes, start=1):
            frame_count = int(metadata["frames"])
            expected_frames += frame_count
            with np.load(episode_dir / "data.npz", allow_pickle=False) as arrays:
                for key in ("qpos", "action", "timestamp"):
                    if len(arrays[key]) != frame_count:
                        raise ValueError(f"{episode_dir}/{key} has {len(arrays[key])} frames, expected {frame_count}")
                captures = {name: cv2.VideoCapture(str(_video_path(episode_dir, name))) for name in camera_names}
                try:
                    for name, capture in captures.items():
                        if not capture.isOpened():
                            raise RuntimeError(f"Failed to open {_video_path(episode_dir, name)}")
                    for frame_index in range(frame_count):
                        frame = {
                            "observation.state": arrays["qpos"][frame_index, action_indices].astype(
                                np.float32, copy=False
                            ),
                            "action": arrays["action"][frame_index, action_indices].astype(np.float32, copy=False),
                            "task": metadata["task"],
                        }
                        for name, capture in captures.items():
                            image = _resize_rgb(
                                _read_rgb(capture, _video_path(episode_dir, name), frame_index),
                                args.target_height,
                                args.target_width,
                            )
                            if image.shape != (args.target_height, args.target_width, 3):
                                raise ValueError(f"Unexpected {name} image shape: {image.shape}")
                            frame[f"observation.images.{name}"] = image
                        dataset.add_frame(frame)
                finally:
                    for capture in captures.values():
                        capture.release()

            dataset.save_episode()
            print(
                f"converted episode {episode_number}/{len(episodes)}: {episode_dir.name} ({frame_count} frames)",
                flush=True,
            )

        dataset.stop_image_writer()
        os.replace(partial_output, args.output)
        published = True
    finally:
        dataset.stop_image_writer()
        if not published:
            shutil.rmtree(partial_output, ignore_errors=True)

    loaded = LeRobotDataset(repo_id=args.repo_id, root=args.output, video_backend="pyav")
    sample = loaded[0]
    if loaded.num_episodes != len(episodes):
        raise RuntimeError(f"Episode count mismatch: {loaded.num_episodes} != {len(episodes)}")
    if loaded.num_frames != expected_frames:
        raise RuntimeError(f"Frame count mismatch: {loaded.num_frames} != {expected_frames}")
    for key in ("observation.state", "action"):
        if tuple(sample[key].shape) != (len(action_names),):
            raise RuntimeError(f"Round-trip validation failed for {key}: {sample[key].shape}")
    for camera_name in camera_names:
        key = f"observation.images.{camera_name}"
        if key not in sample:
            raise RuntimeError(f"Missing decoded camera in round-trip sample: {key}")

    print(
        f"LEROBOT_V21_OK root={args.output} episodes={loaded.num_episodes} "
        f"frames={loaded.num_frames} state_dim={len(action_names)} "
        f"action_dim={len(action_names)} cameras={list(camera_names)}"
    )


if __name__ == "__main__":
    main()
