#!/usr/bin/env python3
"""Extract CRUZR S2 controller-joint archives into a 10 Hz staging dataset.

Run with ROS 2 Humble and the matching custom-message workspace sourced.  The
script is intentionally separate from ``extract_staging.py`` because the 22D
controller position targets are not compatible with the older VR actions.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sqlite3
from typing import Any

import extract_staging as base

SCHEMA_VERSION = "cruzr_s2_openpi_joint_staging_v1"
ACTION_SCHEMA = "upper_body_joint_gripper_action_v1"
ACTION_SEMANTIC = "controller_position_target"
ROBOT_TYPE = "cruzr_s2_joint_position_control"
EXPECTED_EPISODES = 121
EXCLUDED_EPISODES = {"042", "052", "105"}
ACTION_MAX_AGE_NS = 50_000_000

ACTION_NAMES = [
    "L_shoulder_pitch_joint",
    "L_shoulder_roll_joint",
    "L_shoulder_yaw_joint",
    "L_elbow_roll_joint",
    "L_elbow_yaw_joint",
    "L_wrist_pitch_joint",
    "L_wrist_roll_joint",
    "R_shoulder_pitch_joint",
    "R_shoulder_roll_joint",
    "R_shoulder_yaw_joint",
    "R_elbow_roll_joint",
    "R_elbow_yaw_joint",
    "R_wrist_pitch_joint",
    "R_wrist_roll_joint",
    "head_pitch_joint",
    "head_yaw_joint",
    "lifter_pitch_1_joint",
    "lifter_pitch_2_joint",
    "lifter_pitch_3_joint",
    "waist_yaw_joint",
    "left_gripper_pos",
    "right_gripper_pos",
]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="Staging directory; omit with --validate-only")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--max-episodes", type=int, help="Only validate the first N selected episodes")
    parser.add_argument("--task", default=base.TASK)
    args = parser.parse_args()
    if not args.validate_only and args.output is None:
        parser.error("--output is required unless --validate-only is set")
    if args.validate_only and args.output is not None:
        parser.error("--output cannot be used with --validate-only")
    if args.max_episodes is not None and args.max_episodes < 1:
        parser.error("--max-episodes must be positive")
    return args


def _load_actions(episode_dir: Path, robot_offset_ns: int) -> tuple[list[base.TimedRecord], dict[str, Any]]:
    action_path = episode_dir / "archive_v1/actions/joint_action_22d.jsonl"
    actions = [json.loads(line) for line in action_path.read_text(encoding="utf-8").splitlines() if line]
    if not actions:
        raise ValueError(f"No controller joint actions in {action_path}")

    action_manifest = base._json(episode_dir / "joint_action_manifest.json")
    if action_manifest.get("schema_version") != f"cruzr_{ACTION_SCHEMA}":
        raise ValueError(f"{episode_dir.name}: unexpected joint action schema")
    if action_manifest.get("dimension") != 22 or action_manifest.get("layout") != ACTION_NAMES:
        raise ValueError(f"{episode_dir.name}: joint action layout mismatch")
    if action_manifest.get("record_count") != len(actions):
        raise ValueError(f"{episode_dir.name}: joint action count differs from its manifest")

    records = []
    for expected_index, action in enumerate(actions):
        if int(action["frame_index"]) != expected_index:
            raise ValueError(f"{episode_dir.name}: non-contiguous joint action frame indices")
        raw_timestamp_ns = int(action["timestamp_ns"])
        records.append(
            base.TimedRecord(
                raw_timestamp_ns + robot_offset_ns,
                base._finite_vector(action["action"], 22, "controller joint action"),
                int(action["bag_time_ns"]),
                raw_timestamp_ns,
            )
        )
    records, duplicate_count = base._deduplicate(records)
    if duplicate_count:
        raise ValueError(f"{episode_dir.name}: duplicate joint action timestamps")
    return records, {
        "provenance": action_manifest.get("provenance"),
        "schema": action_manifest["schema_version"],
        "source_count": len(actions),
        "deduplicated_count": duplicate_count,
    }


def _extract_episode(episode_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    archive = episode_dir / "archive_v1"
    manifest = base._json(archive / "manifest.json")
    if manifest.get("status") != "complete" or manifest.get("training_projection") != ACTION_SCHEMA:
        raise ValueError(f"{episode_dir.name}: incomplete or incompatible archive")
    database_paths = sorted((archive / "compact_bag").glob("*.db3"))
    if len(database_paths) != 1:
        raise ValueError(f"{episode_dir.name}: expected one compact db3, found {database_paths}")

    connection = sqlite3.connect(f"file:{database_paths[0]}?mode=ro", uri=True)
    try:
        if connection.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise ValueError(f"{episode_dir.name}: SQLite quick_check failed")
        topics = base._topic_ids(connection)
        expected_topics = {
            "/recording/mc/joint_states": "sensor_msgs/msg/JointState",
            "/recording/ecat/left_grip/state": "ecat_task_msgs/msg/GripStatus",
            "/recording/ecat/right_grip/state": "ecat_task_msgs/msg/GripStatus",
        }
        for topic, expected_type in expected_topics.items():
            if topic not in topics or topics[topic][1] != expected_type:
                raise ValueError(f"{episode_dir.name}: expected {topic} with type {expected_type}")

        joint_records, joint_duplicates = base._deserialize_topic(
            connection, topics["/recording/mc/joint_states"][0], base.JointState, base._joint_payload
        )
        left_records, left_duplicates = base._deserialize_topic(
            connection, topics["/recording/ecat/left_grip/state"][0], base.GripStatus, base._gripper_payload
        )
        right_records, right_duplicates = base._deserialize_topic(
            connection, topics["/recording/ecat/right_grip/state"][0], base.GripStatus, base._gripper_payload
        )
        robot_offset_ns = base._percentile_offset(joint_records)
        joint_records = base._shift(joint_records, robot_offset_ns)
        left_records = base._shift(left_records, robot_offset_ns)
        right_records = base._shift(right_records, robot_offset_ns)
        action_records, action_report = _load_actions(episode_dir, robot_offset_ns)
    finally:
        connection.close()

    streams = {
        "observation.joints": joint_records,
        "observation.gripper_left": left_records,
        "observation.gripper_right": right_records,
        "action.joint22": action_records,
        **{
            f"video.{camera}": base._load_video_records(episode_dir, camera, robot_offset_ns) for camera in base.CAMERAS
        },
    }
    timestamps = {key: [record.timestamp_ns for record in records] for key, records in streams.items()}

    alignment_report = base._json(archive / "reports/training_alignment_10hz.json")
    if alignment_report.get("timeline_rate_hz") != base.FPS:
        raise ValueError(f"{episode_dir.name}: archived alignment is not {base.FPS} Hz")
    start_ns = int(alignment_report["episode_start_bag_time_ns"])
    end_ns = int(alignment_report["episode_end_bag_time_ns"])
    candidate_times = list(range(start_ns, end_ns + 1, base.PERIOD_NS))
    if len(candidate_times) != int(alignment_report["sample_count"]):
        raise ValueError(f"{episode_dir.name}: candidate count differs from archived preflight")

    candidate_sources: list[dict[str, base.TimedRecord] | None] = []
    missing_by_candidate: list[list[str]] = []
    for timeline_ns in candidate_times:
        selected: dict[str, base.TimedRecord] = {}
        missing = []
        for key, records in streams.items():
            max_age_ns = ACTION_MAX_AGE_NS if key == "action.joint22" else base.AGE_LIMIT_NS[key]
            record = base._latest(records, timestamps[key], timeline_ns, max_age_ns)
            if record is None:
                missing.append(key)
            else:
                selected[key] = record
        candidate_sources.append(None if missing else selected)
        missing_by_candidate.append(missing)

    valid_indices = [index for index, selected in enumerate(candidate_sources) if selected is not None]
    if not valid_indices:
        raise ValueError(f"{episode_dir.name}: no valid aligned samples")
    first_valid, last_valid = valid_indices[0], valid_indices[-1]
    interior_missing = [
        {"candidate_index": index, "missing": missing_by_candidate[index]}
        for index in range(first_valid, last_valid + 1)
        if candidate_sources[index] is None
    ]
    if interior_missing:
        raise ValueError(f"{episode_dir.name}: interior timeline holes: {interior_missing}")

    frames = []
    for output_index, candidate_index in enumerate(range(first_valid, last_valid + 1)):
        timeline_ns = candidate_times[candidate_index]
        selected = candidate_sources[candidate_index]
        assert selected is not None
        joints = selected["observation.joints"].payload
        left = selected["observation.gripper_left"].payload
        right = selected["observation.gripper_right"].payload
        gripper = [
            left["values"][0],
            right["values"][0],
            left["values"][1],
            right["values"][1],
            left["values"][2],
            right["values"][2],
        ]
        frames.append(
            {
                "frame_index": output_index,
                "source_candidate_index": candidate_index,
                "source_timeline_time_ns": timeline_ns,
                "observation.state": [*joints["position"], left["values"][0], right["values"][0]],
                "observation.joint_position": joints["position"],
                "observation.joint_velocity": joints["velocity"],
                "observation.joint_effort": joints["effort"],
                "observation.gripper": gripper,
                "action": selected["action.joint22"].payload,
                "images": {camera: selected[f"video.{camera}"].payload for camera in base.CAMERAS},
                "source": {key: base._source_info(record, timeline_ns) for key, record in selected.items()},
            }
        )

    expected_robot = int(alignment_report["clock_alignment"]["domains"]["robot"]["offset_ns"])
    if abs(robot_offset_ns - expected_robot) > 1:
        raise ValueError(
            f"{episode_dir.name}: robot clock offset differs from archive: {robot_offset_ns}/{expected_robot}"
        )
    report = {
        "episode": episode_dir.name,
        "candidate_count": len(candidate_times),
        "frame_count": len(frames),
        "trimmed_leading_count": first_valid,
        "trimmed_trailing_count": len(candidate_times) - last_valid - 1,
        "interior_gap_count": 0,
        "first_source_timeline_time_ns": frames[0]["source_timeline_time_ns"],
        "last_source_timeline_time_ns": frames[-1]["source_timeline_time_ns"],
        "clock_offsets_ns": {"robot": robot_offset_ns, "action": robot_offset_ns},
        "deduplicated_source_records": {
            "observation.joints": joint_duplicates,
            "observation.gripper_left": left_duplicates,
            "observation.gripper_right": right_duplicates,
            "action.joint22": action_report["deduplicated_count"],
        },
        "action": action_report,
    }
    return frames, report


def _selected_episodes(raw_root: Path, max_episodes: int | None) -> list[Path]:
    episodes = sorted(path for path in raw_root.iterdir() if path.is_dir() and path.name.isdigit())
    names = {path.name for path in episodes}
    expected = {f"{index:03d}" for index in range(124)}
    if names != expected:
        raise ValueError(
            f"Episode directory set differs from 000..123: "
            f"missing={sorted(expected - names)}, extra={sorted(names - expected)}"
        )
    selected = [path for path in episodes if path.name not in EXCLUDED_EPISODES]
    if max_episodes is not None:
        selected = selected[:max_episodes]
    if max_episodes is None and len(selected) != EXPECTED_EPISODES:
        raise ValueError(f"Expected {EXPECTED_EPISODES} selected episodes, got {len(selected)}")
    return selected


def main() -> None:
    args = _parse_args()
    raw_root = args.raw_root.resolve()
    readme = raw_root / "DATASET_README.md"
    if not readme.is_file():
        raise FileNotFoundError(f"Dataset instructions not found: {readme}")
    selected = _selected_episodes(raw_root, args.max_episodes)
    print(
        f"selection=PASS episodes={len(selected)} action_schema={ACTION_SCHEMA} fps={base.FPS} task={args.task!r}",
        flush=True,
    )

    partial_output = None
    output = None
    if not args.validate_only:
        output = args.output.resolve()
        if output.exists():
            raise FileExistsError(f"Refusing to overwrite staging output: {output}")
        partial_output = output.parent / f".{output.name}.partial"
        if partial_output.exists():
            raise FileExistsError(f"Refusing to remove pre-existing partial output: {partial_output}")
        (partial_output / "episodes").mkdir(parents=True)

    episode_reports = []
    total_frames = 0
    published = False
    try:
        for index, episode_dir in enumerate(selected, start=1):
            frames, report = _extract_episode(episode_dir)
            total_frames += len(frames)
            episode_reports.append(report)
            if partial_output is not None:
                output_path = partial_output / "episodes" / f"{episode_dir.name}.jsonl"
                with output_path.open("w", encoding="utf-8") as handle:
                    for frame in frames:
                        handle.write(json.dumps(frame, separators=(",", ":"), allow_nan=False) + "\n")
                report["frames_sha256"] = base._sha256(output_path)
            print(
                f"episode {index:03d}/{len(selected):03d} source={episode_dir.name} "
                f"candidates={report['candidate_count']} frames={len(frames)} "
                f"trim={report['trimmed_leading_count']}+{report['trimmed_trailing_count']} "
                f"robot_offset_ms={report['clock_offsets_ns']['robot'] / 1e6:.3f}",
                flush=True,
            )

        manifest = {
            "schema_version": SCHEMA_VERSION,
            "raw_root": str(raw_root),
            "dataset_readme_sha256": base._sha256(readme),
            "selection": "conversion_pass_only",
            "selected_episodes": [path.name for path in selected],
            "excluded": {"postprocessing_failure": sorted(EXCLUDED_EPISODES)},
            "expected_episode_count": EXPECTED_EPISODES,
            "fps": base.FPS,
            "task": args.task,
            "episode_count": len(selected),
            "frame_count": total_frames,
            "joint_names": base.JOINT_NAMES,
            "state_names": [*base.JOINT_NAMES, "left_gripper_pos", "right_gripper_pos"],
            "action_names": ACTION_NAMES,
            "action_schema": ACTION_SCHEMA,
            "action_semantic": ACTION_SEMANTIC,
            "robot_type": ROBOT_TYPE,
            "gripper_names": base.GRIPPER_NAMES,
            "cameras": list(base.CAMERAS),
            "age_limits_ms": {
                **{key: value / 1_000_000 for key, value in base.AGE_LIMIT_NS.items() if key != "action.vr22"},
                "action.joint22": ACTION_MAX_AGE_NS / 1_000_000,
            },
            "episodes": episode_reports,
        }
        if partial_output is not None:
            (partial_output / "manifest.json").write_text(
                json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            assert output is not None
            output.parent.mkdir(parents=True, exist_ok=True)
            partial_output.replace(output)
            published = True
            print(f"JOINT_STAGING_OK root={output} episodes={len(selected)} frames={total_frames}")
        else:
            print(f"JOINT_STAGING_VALIDATION_OK episodes={len(selected)} frames={total_frames}")
    finally:
        if partial_output is not None and not published:
            shutil.rmtree(partial_output, ignore_errors=True)


if __name__ == "__main__":
    main()
