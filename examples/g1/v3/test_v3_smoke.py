#!/usr/bin/env python3
"""Validate the smoke v3 dataset (episode_0372 + episode_0449) with v3_adapter."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import traceback

import pytest

_THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_THIS_DIR))

import v3_adapter as v3  # noqa: E402

DATASET_ROOT = Path(os.environ.get("G1_V3_SMOKE_DATASET", "examples/g1/v3/.missing-smoke-dataset"))
REPO_ID = "local/g1_pick_up_tube_left_v3_smoke"
EXPECTED_FPS = 30
EXPECTED_TOTAL_EPISODES = 2
EXPECTED_TOTAL_FRAMES = 1225
EXPECTED_STATE_DIM = 16
EXPECTED_ACTION_DIM = 16
EXPECTED_VIDEOS = (
    "observation.images.head",
    "observation.images.left_wrist",
    "observation.images.right_wrist",
)

pytestmark = [
    pytest.mark.manual,
    pytest.mark.skipif(not DATASET_ROOT.is_dir(), reason="set G1_V3_SMOKE_DATASET to run dataset checks"),
]


def _section(title: str) -> None:
    print(f"\n=== {title} ===")


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)
    print(f"  OK  {message}")


def test_metadata() -> v3.V3DatasetMeta:
    _section("V3DatasetMeta.from_root")
    meta = v3.V3DatasetMeta.from_root(REPO_ID, DATASET_ROOT)
    _check(meta.fps == EXPECTED_FPS, f"fps == {EXPECTED_FPS}")
    _check(meta.total_episodes == EXPECTED_TOTAL_EPISODES, f"total_episodes == {EXPECTED_TOTAL_EPISODES}")
    _check(meta.total_frames == EXPECTED_TOTAL_FRAMES, f"total_frames == {EXPECTED_TOTAL_FRAMES}")
    _check(meta.video_keys == EXPECTED_VIDEOS, f"video_keys == {EXPECTED_VIDEOS}")
    _check(meta.features["observation.state"]["shape"][0] == EXPECTED_STATE_DIM, "state dim == 16")
    _check(meta.features["action"]["shape"][0] == EXPECTED_ACTION_DIM, "action dim == 16")
    print(f"  episodes_loaded={len(meta.episodes)} tasks={meta.tasks}")
    print(f"  ep0 from/to={meta.episodes[0]['dataset_from_index']}/{meta.episodes[0]['dataset_to_index']}")
    print(f"  ep1 from/to={meta.episodes[1]['dataset_from_index']}/{meta.episodes[1]['dataset_to_index']}")
    return meta


def test_dataset_basic(meta: v3.V3DatasetMeta) -> None:
    _section("V3LeRobotDataset.__getitem__(0) single frame")
    dataset = v3.V3LeRobotDataset(repo_id=REPO_ID, root=DATASET_ROOT)
    _check(len(dataset) == EXPECTED_TOTAL_FRAMES, f"len(dataset) == {EXPECTED_TOTAL_FRAMES}")
    sample = dataset[0]
    for vid_key in EXPECTED_VIDEOS:
        _check(vid_key in sample, f"top-level camera key present: {vid_key}")
        image = sample[vid_key]
        _check(image.dtype.name == "uint8", f"{vid_key} dtype uint8")
        _check(image.shape == (480, 640, 3), f"{vid_key} shape (480,640,3), got {image.shape}")
    _check(set(sample["images"].keys()) == set(EXPECTED_VIDEOS), "sample['images'] has all 3 cameras")
    _check(sample["observation.state"].shape == (EXPECTED_STATE_DIM,), "state shape (16,)")
    _check(sample["action"].shape == (EXPECTED_ACTION_DIM,), "action shape (16,)")
    print(
        f"  sample[0] state_min={sample['observation.state'].min():.4f}"
        f" state_max={sample['observation.state'].max():.4f}"
        f" action_min={sample['action'].min():.4f}"
        f" action_max={sample['action'].max():.4f}"
    )
    # last sample
    last = dataset[len(dataset) - 1]
    _check(last["episode_index"] == 1, f"last sample episode_index == 1, got {last['episode_index']}")
    print(f"  last sample episode_index={last['episode_index']}")


def test_video_decode(meta: v3.V3DatasetMeta) -> None:
    _section("_decode_video_frames_pyav head/left/right first+last frame")
    import numpy as np

    for vid_key in EXPECTED_VIDEOS:
        video_path = meta.get_video_file_path(0, vid_key)
        frames = v3._decode_video_frames_pyav(video_path, [0.0, 0.5])
        _check(frames.shape == (2, 480, 640, 3), f"{vid_key} decoded shape (2,480,640,3)")
        _check(frames.dtype == np.uint8, f"{vid_key} dtype uint8")
        _check(int(frames.max()) > 0, f"{vid_key} has non-zero pixels")
    print("  decoded 3 cameras x 2 frames each on episode 0")


def test_delta_timestamps(meta: v3.V3DatasetMeta) -> None:
    _section("V3LeRobotDataset with delta_timestamps (action_horizon=10)")
    dataset = v3.V3LeRobotDataset(
        repo_id=REPO_ID,
        root=DATASET_ROOT,
        delta_timestamps={"action": [t / meta.fps for t in range(10)]},
    )
    sample = dataset[100]
    _check(
        sample["action"].shape == (10, EXPECTED_ACTION_DIM),
        f"action window shape (10, 16), got {sample['action'].shape}",
    )
    _check(
        sample[EXPECTED_VIDEOS[0]].shape == (480, 640, 3),
        f"head image single-frame shape (480,640,3), got {sample[EXPECTED_VIDEOS[0]].shape}",
    )

    video_deltas = {key: [t / meta.fps for t in range(10)] for key in EXPECTED_VIDEOS}
    dataset_window = v3.V3LeRobotDataset(
        repo_id=REPO_ID,
        root=DATASET_ROOT,
        delta_timestamps=video_deltas,
    )
    window_sample = dataset_window[100]
    _check(
        window_sample[EXPECTED_VIDEOS[0]].shape == (10, 480, 640, 3),
        f"head image window shape (10,480,640,3), got {window_sample[EXPECTED_VIDEOS[0]].shape}",
    )
    print("  action_horizon window + per-camera single-frame + video window all OK")


def test_subset_of_episodes() -> None:
    _section("V3LeRobotDataset with explicit episodes subset")
    dataset = v3.V3LeRobotDataset(repo_id=REPO_ID, root=DATASET_ROOT, episodes=[0, 1])
    expected = int(dataset.meta.get_episode(0)["length"]) + int(dataset.meta.get_episode(1)["length"])
    _check(len(dataset) == expected, f"len(dataset) == sum(ep0+ep1)={expected}")
    sample = dataset[0]
    _check(sample["episode_index"] == 0, "first sample belongs to episode 0")
    sample = dataset[len(dataset) - 1]
    _check(sample["episode_index"] == 1, "last sample belongs to episode 1")
    print(f"  subset length {expected} and episode indices OK")


def test_source_manifest() -> None:
    _section("source_manifest.json v3->source mapping")
    import json

    manifest = json.loads((DATASET_ROOT / "source_manifest.json").read_text())
    _check(manifest["codebase_version"] == "v3.0", "manifest codebase_version v3.0")
    _check(manifest["target_fps"] == 30, "manifest target_fps 30")
    _check(len(manifest["episodes"]) == 2, f"manifest has 2 episodes, got {len(manifest['episodes'])}")
    for row in manifest["episodes"]:
        print(
            f"  v3_ep_index={row['v3_episode_index']} src={row['source_episode_name']} "
            f"frames={row['v3_emitted_frame_count']} task={row['task_text'][:50]!r}"
        )
    print("  source_manifest.json OK")


def main() -> int:
    try:
        meta = test_metadata()
        test_dataset_basic(meta)
        test_video_decode(meta)
        test_delta_timestamps(meta)
        test_subset_of_episodes()
        test_source_manifest()
    except Exception:
        traceback.print_exc()
        return 1
    print("\nALL_TESTS_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
