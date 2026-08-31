#!/usr/bin/env python3
"""Package CRUZR S2 staging records as a standard LeRobot v2.1 dataset."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
from typing import Any

import cv2
import numpy as np

STAGING_SCHEMA = "cruzr_s2_openpi_staging_v1"
CAMERA_SHAPES = {
    "wrist_left": (480, 640, 3),
    "wrist_right": (480, 640, 3),
    "head": (576, 960, 3),
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--staging-root", type=Path, required=True)
    parser.add_argument("--repo-id", required=True, help="LeRobot repo id, e.g. local/cruzr_s2_pick_place_v21")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        help="Writable temporary Hugging Face cache used for round-trip validation",
    )
    return parser.parse_args()


class SequentialVideoReader:
    def __init__(self, path: Path):
        self.path = path
        self.capture = cv2.VideoCapture(str(path))
        if not self.capture.isOpened():
            raise RuntimeError(f"Failed to open {path}")
        self.next_index = 0
        self.last_index = -1
        self.last_rgb: np.ndarray | None = None

    def read(self, target_index: int) -> np.ndarray:
        if target_index == self.last_index and self.last_rgb is not None:
            return self.last_rgb.copy()
        if target_index < self.next_index:
            raise ValueError(f"Non-monotonic frame request for {self.path}: {target_index} < {self.next_index}")
        while self.next_index <= target_index:
            ok, bgr = self.capture.read()
            if not ok or bgr is None:
                raise RuntimeError(f"Failed to decode {self.path} at frame {self.next_index}")
            current_index = self.next_index
            self.next_index += 1
        self.last_index = current_index
        self.last_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return self.last_rgb.copy()

    def close(self) -> None:
        self.capture.release()


def _float32(values: Any, shape: tuple[int, ...], label: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32)
    if array.shape != shape:
        raise ValueError(f"{label}: expected shape {shape}, got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"{label}: non-finite values")
    return array


def _features(manifest: dict[str, Any]) -> dict[str, Any]:
    vector_features = {
        "observation.state": (24, manifest["state_names"]),
        "observation.joint_position": (22, manifest["joint_names"]),
        "observation.joint_velocity": (22, manifest["joint_names"]),
        "observation.joint_effort": (22, manifest["joint_names"]),
        "observation.gripper": (6, manifest["gripper_names"]),
        "action": (13, manifest["action_names"]),
        "action.vr22": (22, manifest["vr22_names"]),
    }
    return {
        **{
            key: {"dtype": "float32", "shape": (dimension,), "names": {"values": names}}
            for key, (dimension, names) in vector_features.items()
        },
        **{
            f"observation.images.{camera}": {
                "dtype": "video",
                "shape": shape,
                "names": ["height", "width", "channel"],
            }
            for camera, shape in CAMERA_SHAPES.items()
        },
    }


def main() -> None:
    args = _parse_args()
    if "/" not in args.repo_id:
        raise ValueError("--repo-id must contain a namespace")
    staging_root = args.staging_root.resolve()
    manifest = json.loads((staging_root / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema_version") != STAGING_SCHEMA:
        raise ValueError(f"Unsupported staging schema: {manifest.get('schema_version')}")
    if manifest.get("selection") != "conversion_pass_only":
        raise ValueError("Training packaging requires the documented conversion-PASS-only selection")
    if manifest.get("episode_count") != 95:
        raise ValueError(f"Expected 95 PASS episodes, got {manifest.get('episode_count')}")

    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output}")
    partial_output = output.parent / f".{output.name}.partial"
    if partial_output.exists():
        raise FileExistsError(f"Refusing to remove pre-existing partial output: {partial_output}")

    cache_dir = args.cache_dir.resolve() if args.cache_dir is not None else output.parent / f".{output.name}.hf_cache"
    # Hugging Face datasets otherwise defaults to ~/.cache, which may be
    # read-only in a managed training workspace. These variables must be set
    # before importing LeRobot/datasets.
    os.environ["HF_HOME"] = str(cache_dir)
    os.environ["HF_DATASETS_CACHE"] = str(cache_dir / "datasets")

    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

    output.parent.mkdir(parents=True, exist_ok=True)
    dataset = LeRobotDataset.create(
        repo_id=args.repo_id,
        root=partial_output,
        fps=int(manifest["fps"]),
        robot_type="cruzr_s2_right_vr_teleoperation",
        features=_features(manifest),
        use_videos=True,
        image_writer_threads=6,
        video_backend="pyav",
    )

    expected_frames = 0
    published = False
    try:
        for episode_number, episode_name in enumerate(manifest["selected_episodes"], start=1):
            episode_path = staging_root / "episodes" / f"{episode_name}.jsonl"
            raw_episode = Path(manifest["raw_root"]) / episode_name
            readers = {
                camera: SequentialVideoReader(raw_episode / f"archive_v1/videos/{camera}.mp4")
                for camera in CAMERA_SHAPES
            }
            frame_count = 0
            try:
                with episode_path.open(encoding="utf-8") as handle:
                    for line in handle:
                        source = json.loads(line)
                        if int(source["frame_index"]) != frame_count:
                            raise ValueError(f"{episode_name}: non-contiguous staging frame indices")
                        frame = {
                            "observation.state": _float32(source["observation.state"], (24,), "state"),
                            "observation.joint_position": _float32(
                                source["observation.joint_position"], (22,), "joint_position"
                            ),
                            "observation.joint_velocity": _float32(
                                source["observation.joint_velocity"], (22,), "joint_velocity"
                            ),
                            "observation.joint_effort": _float32(
                                source["observation.joint_effort"], (22,), "joint_effort"
                            ),
                            "observation.gripper": _float32(source["observation.gripper"], (6,), "gripper"),
                            "action": _float32(source["action"], (13,), "action"),
                            "action.vr22": _float32(source["action.vr22"], (22,), "action.vr22"),
                            "task": manifest["task"],
                        }
                        for camera, expected_shape in CAMERA_SHAPES.items():
                            image = readers[camera].read(int(source["images"][camera]["frame_index"]))
                            if image.shape != expected_shape:
                                raise ValueError(
                                    f"{episode_name}/{camera}: expected {expected_shape}, got {image.shape}"
                                )
                            frame[f"observation.images.{camera}"] = image
                        dataset.add_frame(frame)
                        frame_count += 1
            finally:
                for reader in readers.values():
                    reader.close()
            if frame_count != int(manifest["episodes"][episode_number - 1]["frame_count"]):
                raise ValueError(f"{episode_name}: staging manifest frame count mismatch")
            expected_frames += frame_count
            dataset.save_episode()
            print(
                f"packed episode {episode_number:03d}/{manifest['episode_count']:03d} "
                f"source={episode_name} frames={frame_count}",
                flush=True,
            )

        dataset.stop_image_writer()
        (partial_output / "conversion_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        loaded = LeRobotDataset(repo_id=args.repo_id, root=partial_output, video_backend="pyav")
        if loaded.num_episodes != int(manifest["episode_count"]):
            raise RuntimeError(f"Episode count mismatch: {loaded.num_episodes}")
        if loaded.num_frames != expected_frames or expected_frames != int(manifest["frame_count"]):
            raise RuntimeError(
                f"Frame count mismatch: loaded={loaded.num_frames}, packed={expected_frames}, "
                f"manifest={manifest['frame_count']}"
            )
        validation_indices = sorted({0, loaded.num_frames // 2, loaded.num_frames - 1})
        for index in validation_indices:
            sample = loaded[index]
            for key, shape in {
                "observation.state": (24,),
                "action": (13,),
                "action.vr22": (22,),
            }.items():
                if tuple(sample[key].shape) != shape:
                    raise RuntimeError(f"Round-trip validation failed for {key}: {sample[key].shape}")
            for camera in CAMERA_SHAPES:
                if f"observation.images.{camera}" not in sample:
                    raise RuntimeError(f"Missing decoded camera: {camera}")
        del loaded
        os.replace(partial_output, output)
        published = True
    finally:
        dataset.stop_image_writer()
        if not published:
            shutil.rmtree(partial_output, ignore_errors=True)
        shutil.rmtree(cache_dir, ignore_errors=True)

    print(
        f"LEROBOT_V21_OK root={output} repo_id={args.repo_id} "
        f"episodes={manifest['episode_count']} frames={expected_frames} fps={manifest['fps']}"
    )


if __name__ == "__main__":
    main()
