#!/usr/bin/env python3
"""Extract CRUZR S2 archives into a version-neutral, 10 Hz staging dataset.

Run this script with the ROS 2 Humble Python 3.10 environment and the custom
message workspace sourced.  It reads the compact bags without modifying the
raw dataset.  ``pack_lerobot_v21.py`` consumes the resulting staging directory.
"""

from __future__ import annotations

import argparse
import bisect
import dataclasses
import hashlib
import json
import math
from pathlib import Path
import shutil
import sqlite3
from typing import Any

from ecat_task_msgs.msg import GripStatus
import numpy as np
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import JointState

SCHEMA_VERSION = "cruzr_s2_openpi_staging_v1"
FPS = 10
PERIOD_NS = 100_000_000
TASK = "pick up and place the bottle"

# DATASET_README.md (2026-08-19) recommends the 95 conversion-PASS episodes
# for the first training run.  WARN episodes require manual review; FAIL
# episodes contain an interior timeline hole and must not be packaged.
RECORDING_FAILURES = {"041"}
TIMELINE_FAILURES = {"074", "079", "086", "091", "092", "095", "105", "107", "108"}
CONVERSION_WARNINGS = {"043", "047", "048", "080"}

JOINT_NAMES = [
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
    "driving_wheel_left_joint",
    "driving_wheel_right_joint",
    "head_pitch_joint",
    "head_yaw_joint",
    "lifter_pitch_1_joint",
    "lifter_pitch_2_joint",
    "lifter_pitch_3_joint",
    "waist_yaw_joint",
]
ACTION_INDICES = [0, 1, 2, 3, 11, 12, 13, 14, 15, 16, 17, 19, 21]
ACTION_NAMES = [
    "head_qx",
    "head_qy",
    "head_qz",
    "head_qw",
    "right_hand_x",
    "right_hand_y",
    "right_hand_z",
    "right_hand_qx",
    "right_hand_qy",
    "right_hand_qz",
    "right_hand_qw",
    "right_squeeze",
    "right_trigger",
]
VR22_NAMES = [
    "head_qx",
    "head_qy",
    "head_qz",
    "head_qw",
    "left_hand_x",
    "left_hand_y",
    "left_hand_z",
    "left_hand_qx",
    "left_hand_qy",
    "left_hand_qz",
    "left_hand_qw",
    "right_hand_x",
    "right_hand_y",
    "right_hand_z",
    "right_hand_qx",
    "right_hand_qy",
    "right_hand_qz",
    "right_hand_qw",
    "left_squeeze",
    "right_squeeze",
    "left_trigger",
    "right_trigger",
]
GRIPPER_NAMES = ["left.pos", "right.pos", "left.vel", "right.vel", "left.cur", "right.cur"]
CAMERAS = ("wrist_left", "wrist_right", "head")
AGE_LIMIT_NS = {
    "observation.joints": 70_000_000,
    "observation.gripper_left": 100_000_000,
    "observation.gripper_right": 100_000_000,
    "action.vr22": 25_000_000,
    "video.wrist_left": 100_000_000,
    "video.wrist_right": 100_000_000,
    "video.head": 160_000_000,
}


@dataclasses.dataclass(frozen=True)
class TimedRecord:
    timestamp_ns: int
    payload: Any
    bag_time_ns: int | None = None
    raw_timestamp_ns: int | None = None


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="Staging directory; omit with --validate-only")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--max-episodes", type=int, help="Only process the first N selected episodes")
    parser.add_argument("--task", default=TASK)
    args = parser.parse_args()
    if not args.validate_only and args.output is None:
        parser.error("--output is required unless --validate-only is set")
    if args.validate_only and args.output is not None:
        parser.error("--output cannot be used with --validate-only")
    if args.max_episodes is not None and args.max_episodes < 1:
        parser.error("--max-episodes must be positive")
    return args


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _stamp_ns(message: Any) -> int:
    stamp = message.header.stamp
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def _finite_vector(values: Any, expected: int, label: str) -> list[float]:
    vector = np.asarray(values, dtype=np.float64)
    if vector.shape != (expected,):
        raise ValueError(f"{label}: expected shape {(expected,)}, got {vector.shape}")
    if not np.isfinite(vector).all():
        raise ValueError(f"{label}: non-finite values")
    return vector.tolist()


def _deduplicate(records: list[TimedRecord]) -> tuple[list[TimedRecord], int]:
    """Keep the latest bag record for each source timestamp."""
    by_timestamp: dict[int, TimedRecord] = {}
    for record in sorted(records, key=lambda item: (item.timestamp_ns, item.bag_time_ns or -1)):
        by_timestamp[record.timestamp_ns] = record
    result = sorted(by_timestamp.values(), key=lambda item: item.timestamp_ns)
    return result, len(records) - len(result)


def _percentile_offset(records: list[TimedRecord]) -> int:
    offsets = [record.bag_time_ns - record.timestamp_ns for record in records if record.bag_time_ns is not None]
    if not offsets:
        raise ValueError("Cannot estimate a clock offset without bag receive times")
    return round(float(np.percentile(np.asarray(offsets, dtype=np.int64), 5)))


def _topic_ids(connection: sqlite3.Connection) -> dict[str, tuple[int, str]]:
    return {
        name: (int(topic_id), message_type)
        for topic_id, name, message_type in connection.execute("SELECT id, name, type FROM topics")
    }


def _deserialize_topic(
    connection: sqlite3.Connection,
    topic_id: int,
    message_type: type,
    payload_fn: Any,
) -> tuple[list[TimedRecord], int]:
    records = []
    for bag_time_ns, serialized in connection.execute(
        "SELECT timestamp, data FROM messages WHERE topic_id = ? ORDER BY timestamp", (topic_id,)
    ):
        message = deserialize_message(serialized, message_type)
        header_ns = _stamp_ns(message)
        records.append(TimedRecord(header_ns, payload_fn(message), int(bag_time_ns), header_ns))
    return _deduplicate(records)


def _joint_payload(message: JointState) -> dict[str, list[float]]:
    names = list(message.name)
    if len(names) != len(set(names)):
        raise ValueError("JointState contains duplicate joint names")
    if set(names) != set(JOINT_NAMES):
        missing = sorted(set(JOINT_NAMES) - set(names))
        extra = sorted(set(names) - set(JOINT_NAMES))
        raise ValueError(f"JointState schema mismatch: missing={missing}, extra={extra}")
    indices = [names.index(name) for name in JOINT_NAMES]
    return {
        "position": _finite_vector([message.position[index] for index in indices], 22, "joint position"),
        "velocity": _finite_vector([message.velocity[index] for index in indices], 22, "joint velocity"),
        "effort": _finite_vector([message.effort[index] for index in indices], 22, "joint effort"),
    }


def _gripper_payload(message: GripStatus) -> dict[str, Any]:
    values = _finite_vector([message.pos, message.vel, message.cur], 3, "gripper state")
    return {
        "values": values,
        "status": [int(message.init_state), int(message.grip_state), int(message.error_code), int(message.homed)],
    }


def _normalize_quaternions(actions: list[dict[str, Any]]) -> dict[str, Any]:
    previous: dict[tuple[int, int], np.ndarray] = {}
    min_input_norm = math.inf
    max_input_norm = 0.0
    max_output_error = 0.0
    sign_flips = 0
    for record in actions:
        values = np.asarray(record["action"], dtype=np.float64)
        if values.shape != (22,) or not np.isfinite(values).all():
            raise ValueError(f"Invalid VR action at source frame {record.get('frame_index')}")
        for group in ((0, 4), (7, 11), (14, 18)):
            quaternion = values[group[0] : group[1]]
            norm = float(np.linalg.norm(quaternion))
            min_input_norm = min(min_input_norm, norm)
            max_input_norm = max(max_input_norm, norm)
            if norm < 1e-8:
                raise ValueError(f"Zero quaternion at source frame {record.get('frame_index')}, group={group}")
            quaternion = quaternion / norm
            if group in previous and float(np.dot(previous[group], quaternion)) < 0:
                quaternion = -quaternion
                sign_flips += 1
            values[group[0] : group[1]] = quaternion
            previous[group] = quaternion
            max_output_error = max(max_output_error, abs(float(np.linalg.norm(quaternion)) - 1.0))
        record["action"] = values.tolist()
    return {
        "input_norm_min": min_input_norm,
        "input_norm_max": max_input_norm,
        "output_max_norm_error": max_output_error,
        "sign_flip_count": sign_flips,
    }


def _load_actions(
    episode_dir: Path,
    connection: sqlite3.Connection,
    topics: dict[str, tuple[int, str]],
) -> tuple[list[TimedRecord], int, dict[str, Any]]:
    action_path = episode_dir / "archive_v1/actions/vr_action_22d.jsonl"
    actions = [json.loads(line) for line in action_path.read_text(encoding="utf-8").splitlines() if line]
    if not actions:
        raise ValueError(f"No VR actions in {action_path}")
    quaternion_report = _normalize_quaternions(actions)
    provenance = _json(episode_dir / "vr_action_manifest.json").get("provenance", "controller_log_recovery")

    vr_offset_ns = 0
    action_bag_times: dict[int, int] = {}
    if provenance == "ros_topics":
        topic_name = "/pico_vr/tele_data"
        if topic_name not in topics:
            raise ValueError(f"{episode_dir.name}: {topic_name} missing for ros_topics actions")
        tele_records, _ = _deserialize_topic(connection, topics[topic_name][0], JointState, lambda _message: None)
        action_bag_times = {record.timestamp_ns: int(record.bag_time_ns) for record in tele_records}
        offset_records = []
        for action in actions:
            timestamp_ns = int(action["timestamp_ns"])
            bag_time_ns = action.get("bag_time_ns", action_bag_times.get(timestamp_ns))
            if bag_time_ns is None:
                raise ValueError(f"{episode_dir.name}: action timestamp {timestamp_ns} has no matching tele_data")
            offset_records.append(TimedRecord(timestamp_ns, None, int(bag_time_ns), timestamp_ns))
        vr_offset_ns = _percentile_offset(offset_records)

    records = []
    for expected_index, action in enumerate(actions):
        if int(action["frame_index"]) != expected_index:
            raise ValueError(f"{episode_dir.name}: non-contiguous VR frame indices")
        raw_timestamp_ns = int(action["timestamp_ns"])
        bag_time_ns = action.get("bag_time_ns", action_bag_times.get(raw_timestamp_ns))
        records.append(
            TimedRecord(
                raw_timestamp_ns + vr_offset_ns,
                action["action"],
                None if bag_time_ns is None else int(bag_time_ns),
                raw_timestamp_ns,
            )
        )
    records, duplicate_count = _deduplicate(records)
    return (
        records,
        vr_offset_ns,
        {
            "provenance": provenance,
            "source_count": len(actions),
            "deduplicated_count": duplicate_count,
            "quaternion": quaternion_report,
        },
    )


def _load_video_records(episode_dir: Path, camera: str, robot_offset_ns: int) -> list[TimedRecord]:
    sidecar = episode_dir / f"archive_v1/videos/{camera}.frames.jsonl"
    records = []
    for line in sidecar.read_text(encoding="utf-8").splitlines():
        source = json.loads(line)
        raw_timestamp_ns = int(source["header_stamp_ns"])
        records.append(
            TimedRecord(
                raw_timestamp_ns + robot_offset_ns,
                {
                    "frame_index": int(source["frame_index"]),
                    "video_pts_ns": int(source["video_pts_ns"]),
                },
                int(source.get("bag_time_ns", source["receive_time_ns"])),
                raw_timestamp_ns,
            )
        )
    records, duplicate_count = _deduplicate(records)
    if duplicate_count:
        raise ValueError(f"{episode_dir.name}/{camera}: duplicate video header timestamps")
    video_path = episode_dir / f"archive_v1/videos/{camera}.mp4"
    if not video_path.is_file():
        raise FileNotFoundError(video_path)
    return records


def _shift(records: list[TimedRecord], offset_ns: int) -> list[TimedRecord]:
    return [
        TimedRecord(record.timestamp_ns + offset_ns, record.payload, record.bag_time_ns, record.raw_timestamp_ns)
        for record in records
    ]


def _latest(records: list[TimedRecord], timestamps: list[int], timeline_ns: int, max_age_ns: int) -> TimedRecord | None:
    index = bisect.bisect_right(timestamps, timeline_ns) - 1
    if index < 0 or timeline_ns - timestamps[index] > max_age_ns:
        return None
    return records[index]


def _source_info(record: TimedRecord, timeline_ns: int) -> dict[str, Any]:
    result = {
        "timestamp_ns": record.timestamp_ns,
        "age_ms": (timeline_ns - record.timestamp_ns) / 1_000_000,
    }
    if record.raw_timestamp_ns is not None:
        result["raw_timestamp_ns"] = record.raw_timestamp_ns
    if record.bag_time_ns is not None:
        result["bag_time_ns"] = record.bag_time_ns
    return result


def _extract_episode(episode_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    archive = episode_dir / "archive_v1"
    manifest = _json(archive / "manifest.json")
    if manifest.get("status") != "complete":
        raise ValueError(f"{episode_dir.name}: archive status is {manifest.get('status')!r}")
    database_paths = sorted((archive / "compact_bag").glob("*.db3"))
    if len(database_paths) != 1:
        raise ValueError(f"{episode_dir.name}: expected one compact db3, found {database_paths}")

    connection = sqlite3.connect(f"file:{database_paths[0]}?mode=ro", uri=True)
    try:
        if connection.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise ValueError(f"{episode_dir.name}: SQLite quick_check failed")
        topics = _topic_ids(connection)
        expected_topics = {
            "/recording/mc/joint_states": "sensor_msgs/msg/JointState",
            "/recording/ecat/left_grip/state": "ecat_task_msgs/msg/GripStatus",
            "/recording/ecat/right_grip/state": "ecat_task_msgs/msg/GripStatus",
        }
        for topic, expected_type in expected_topics.items():
            if topic not in topics or topics[topic][1] != expected_type:
                raise ValueError(f"{episode_dir.name}: expected {topic} with type {expected_type}")

        joint_records, joint_duplicates = _deserialize_topic(
            connection, topics["/recording/mc/joint_states"][0], JointState, _joint_payload
        )
        left_records, left_duplicates = _deserialize_topic(
            connection, topics["/recording/ecat/left_grip/state"][0], GripStatus, _gripper_payload
        )
        right_records, right_duplicates = _deserialize_topic(
            connection, topics["/recording/ecat/right_grip/state"][0], GripStatus, _gripper_payload
        )
        robot_offset_ns = _percentile_offset(joint_records)
        joint_records = _shift(joint_records, robot_offset_ns)
        left_records = _shift(left_records, robot_offset_ns)
        right_records = _shift(right_records, robot_offset_ns)
        action_records, vr_offset_ns, action_report = _load_actions(episode_dir, connection, topics)
    finally:
        connection.close()

    streams = {
        "observation.joints": joint_records,
        "observation.gripper_left": left_records,
        "observation.gripper_right": right_records,
        "action.vr22": action_records,
        **{f"video.{camera}": _load_video_records(episode_dir, camera, robot_offset_ns) for camera in CAMERAS},
    }
    timestamps = {key: [record.timestamp_ns for record in records] for key, records in streams.items()}

    alignment_report = _json(archive / "reports/training_alignment_10hz.json")
    start_ns = int(alignment_report["episode_start_bag_time_ns"])
    end_ns = int(alignment_report["episode_end_bag_time_ns"])
    candidate_times = list(range(start_ns, end_ns + 1, PERIOD_NS))
    if len(candidate_times) != int(alignment_report["sample_count"]):
        raise ValueError(f"{episode_dir.name}: candidate count differs from archived preflight")

    candidate_sources: list[dict[str, TimedRecord] | None] = []
    missing_by_candidate: list[list[str]] = []
    for timeline_ns in candidate_times:
        selected: dict[str, TimedRecord] = {}
        missing = []
        for key, records in streams.items():
            record = _latest(records, timestamps[key], timeline_ns, AGE_LIMIT_NS[key])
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
        action_vr22 = selected["action.vr22"].payload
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
                "action": [action_vr22[index] for index in ACTION_INDICES],
                "action.vr22": action_vr22,
                "images": {camera: selected[f"video.{camera}"].payload for camera in CAMERAS},
                "source": {key: _source_info(record, timeline_ns) for key, record in selected.items()},
            }
        )

    expected_clock = alignment_report.get("clock_alignment", {}).get("domains", {})
    if expected_clock:
        expected_robot = int(expected_clock["robot"]["offset_ns"])
        expected_vr = int(expected_clock["vr"]["offset_ns"])
        if abs(robot_offset_ns - expected_robot) > 1 or abs(vr_offset_ns - expected_vr) > 1:
            raise ValueError(
                f"{episode_dir.name}: clock offsets disagree with archive report: "
                f"robot={robot_offset_ns}/{expected_robot}, vr={vr_offset_ns}/{expected_vr}"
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
        "clock_offsets_ns": {"robot": robot_offset_ns, "vr": vr_offset_ns},
        "deduplicated_source_records": {
            "observation.joints": joint_duplicates,
            "observation.gripper_left": left_duplicates,
            "observation.gripper_right": right_duplicates,
            "action.vr22": action_report["deduplicated_count"],
        },
        "action": action_report,
    }
    return frames, report


def _selected_episodes(raw_root: Path, max_episodes: int | None) -> list[Path]:
    episodes = sorted(path for path in raw_root.iterdir() if path.is_dir() and path.name.isdigit())
    names = {path.name for path in episodes}
    expected = {f"{index:03d}" for index in range(109)}
    if names != expected:
        raise ValueError(f"Episode directory set differs from 000..108: missing={sorted(expected - names)}")
    excluded = RECORDING_FAILURES | TIMELINE_FAILURES | CONVERSION_WARNINGS
    selected = [path for path in episodes if path.name not in excluded]
    if max_episodes is not None:
        selected = selected[:max_episodes]
    if max_episodes is None and len(selected) != 95:
        raise ValueError(f"Expected 95 selected episodes, got {len(selected)}")
    return selected


def main() -> None:
    args = _parse_args()
    raw_root = args.raw_root.resolve()
    readme = raw_root / "DATASET_README.md"
    if not readme.is_file():
        raise FileNotFoundError(f"Dataset instructions not found: {readme}")
    selected = _selected_episodes(raw_root, args.max_episodes)
    print(
        f"selection=PASS episodes={len(selected)} fps={FPS} task={args.task!r}",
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
                report["frames_sha256"] = _sha256(output_path)
            print(
                f"episode {index:03d}/{len(selected):03d} source={episode_dir.name} "
                f"candidates={report['candidate_count']} frames={len(frames)} "
                f"trim={report['trimmed_leading_count']}+{report['trimmed_trailing_count']} "
                f"robot_offset_ms={report['clock_offsets_ns']['robot'] / 1e6:.3f} "
                f"vr_offset_ms={report['clock_offsets_ns']['vr'] / 1e6:.3f}",
                flush=True,
            )

        manifest = {
            "schema_version": SCHEMA_VERSION,
            "raw_root": str(raw_root),
            "dataset_readme_sha256": _sha256(readme),
            "selection": "conversion_pass_only",
            "selected_episodes": [path.name for path in selected],
            "excluded": {
                "recording_failure": sorted(RECORDING_FAILURES),
                "timeline_failure": sorted(TIMELINE_FAILURES),
                "conversion_warning": sorted(CONVERSION_WARNINGS),
            },
            "fps": FPS,
            "task": args.task,
            "episode_count": len(selected),
            "frame_count": total_frames,
            "joint_names": JOINT_NAMES,
            "state_names": [*JOINT_NAMES, "left_gripper_pos", "right_gripper_pos"],
            "action_names": ACTION_NAMES,
            "vr22_names": VR22_NAMES,
            "gripper_names": GRIPPER_NAMES,
            "cameras": list(CAMERAS),
            "age_limits_ms": {key: value / 1_000_000 for key, value in AGE_LIMIT_NS.items()},
            "episodes": episode_reports,
        }
        if partial_output is not None:
            (partial_output / "manifest.json").write_text(
                json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
            )
            assert output is not None
            output.parent.mkdir(parents=True, exist_ok=True)
            partial_output.replace(output)
            published = True
            print(f"STAGING_OK root={output} episodes={len(selected)} frames={total_frames}")
        else:
            print(f"STAGING_VALIDATION_OK episodes={len(selected)} frames={total_frames}")
    finally:
        if partial_output is not None and not published:
            shutil.rmtree(partial_output, ignore_errors=True)


if __name__ == "__main__":
    main()
