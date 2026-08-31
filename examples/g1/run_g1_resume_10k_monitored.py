#!/usr/bin/env python3
"""Run a G1 continuation job with GPU, CPU, and RAM monitoring.

The child process always gets XLA_PYTHON_CLIENT_PREALLOCATE=false. An optional
memory fraction changes the allocator ceiling without reserving that fraction
at startup, so process GPU memory still reflects on-demand allocations.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import datetime as dt
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

import g1_resume_10k_config as defaults
import psutil

GPU_FIELDS = (
    "index",
    "uuid",
    "name",
    "memory.total",
    "memory.used",
    "memory.free",
    "utilization.gpu",
    "utilization.memory",
)
CSV_FIELDS = (
    "timestamp",
    "elapsed_seconds",
    "gpu_index",
    "gpu_uuid",
    "gpu_name",
    "gpu_total_mib",
    "gpu_device_used_mib",
    "gpu_device_delta_from_baseline_mib",
    "gpu_device_free_mib",
    "training_process_gpu_mib",
    "gpu_util_percent",
    "gpu_memory_util_percent",
    "training_tree_cpu_percent",
    "training_tree_cpu_cores",
    "system_cpu_percent",
    "training_tree_rss_gib",
    "training_pids",
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--trainer-script",
        type=Path,
        default=Path(__file__).with_name("openpi_g1_resume_10k.py"),
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--run-label", default="g1-resume-10k", help=argparse.SUPPRESS)
    parser.add_argument("--lerobot-home", type=Path, default=defaults.LEROBOT_HOME)
    parser.add_argument("--checkpoint-dir", type=Path, default=defaults.CHECKPOINT_DIR)
    parser.add_argument("--assets-base-dir", type=Path, default=defaults.ASSETS_BASE_DIR)
    parser.add_argument("--repo-id", default=defaults.REPO_ID)
    parser.add_argument("--prompt", default=defaults.PROMPT)
    parser.add_argument("--target-total-steps", type=int, default=defaults.TARGET_TOTAL_STEPS)
    parser.add_argument("--batch-size", type=int, default=defaults.BATCH_SIZE)
    parser.add_argument("--num-workers", type=int, default=defaults.NUM_WORKERS)
    parser.add_argument("--save-interval", type=int, default=defaults.SAVE_INTERVAL)
    parser.add_argument("--interval", type=float, default=defaults.MONITOR_INTERVAL_SECONDS)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--memory-fraction",
        type=float,
        help="Set JAX's maximum GPU-memory fraction without enabling startup preallocation.",
    )
    allocator_group = parser.add_mutually_exclusive_group()
    allocator_group.add_argument(
        "--platform-allocator",
        action="store_true",
        help="Use exact deallocation for a diagnostic run; this can make training much slower.",
    )
    allocator_group.add_argument(
        "--cuda-malloc-async",
        action="store_true",
        help="Use CUDA's growing asynchronous pool to reduce BFC fragmentation without fixed preallocation.",
    )
    args = parser.parse_args()
    if args.interval <= 0:
        raise ValueError("Monitoring interval must be positive")
    if args.memory_fraction is not None and not 0 < args.memory_fraction <= 1:
        raise ValueError("Memory fraction must be greater than 0 and at most 1")
    return args


def _number(value: str) -> float | None:
    value = value.strip()
    if not value or value.upper() == "N/A":
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _run_nvidia_smi(query: str) -> list[list[str]]:
    result = subprocess.run(
        ["nvidia-smi", query, "--format=csv,noheader,nounits"],
        check=True,
        capture_output=True,
        text=True,
    )
    return [next(csv.reader([line], skipinitialspace=True)) for line in result.stdout.splitlines() if line.strip()]


def _gpu_rows() -> list[dict[str, str]]:
    rows = _run_nvidia_smi(f"--query-gpu={','.join(GPU_FIELDS)}")
    return [dict(zip(GPU_FIELDS, row, strict=True)) for row in rows]


def _process_gpu_memory() -> dict[tuple[str, int], float]:
    try:
        rows = _run_nvidia_smi("--query-compute-apps=gpu_uuid,pid,used_gpu_memory")
    except subprocess.CalledProcessError:
        return {}
    result: dict[tuple[str, int], float] = {}
    for uuid, pid, used_memory in rows:
        parsed_memory = _number(used_memory)
        try:
            parsed_pid = int(pid)
        except ValueError:
            continue
        if parsed_memory is not None:
            result[(uuid.strip(), parsed_pid)] = parsed_memory
    return result


def _process_tree(root_pid: int) -> list[psutil.Process]:
    try:
        root = psutil.Process(root_pid)
        return [root, *root.children(recursive=True)]
    except psutil.Error:
        return []


def _prime_cpu_counters(processes: list[psutil.Process]) -> None:
    for process in processes:
        with contextlib.suppress(psutil.Error):
            process.cpu_percent(None)


def _tee_output(stream, output_path: Path) -> None:
    with output_path.open("w", encoding="utf-8", buffering=1) as output:
        for line in iter(stream.readline, ""):
            sys.stdout.write(line)
            sys.stdout.flush()
            output.write(line)


def _make_output_dir(requested: Path | None, run_label: str) -> Path:
    if requested is not None:
        output_dir = requested.resolve()
    else:
        timestamp = dt.datetime.now(dt.UTC).astimezone().strftime("%Y%m%d-%H%M%S")
        output_dir = defaults.MONITOR_OUTPUT_BASE_DIR / f"{run_label}-{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=False)
    return output_dir


def _training_command(args: argparse.Namespace) -> list[str]:
    return [
        sys.executable,
        "-u",
        str(args.trainer_script.resolve()),
        "--lerobot-home",
        str(args.lerobot_home.resolve()),
        "--checkpoint-dir",
        str(args.checkpoint_dir.resolve()),
        "--assets-base-dir",
        str(args.assets_base_dir.resolve()),
        "--repo-id",
        args.repo_id,
        "--prompt",
        args.prompt,
        "--target-total-steps",
        str(args.target_total_steps),
        "--batch-size",
        str(args.batch_size),
        "--num-workers",
        str(args.num_workers),
        "--save-interval",
        str(args.save_interval),
    ]


def main() -> int:
    args = _parse_args()
    try:
        baseline_gpus = _gpu_rows()
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"GPU preflight failed; training was not started: {exc}") from exc
    if not baseline_gpus:
        raise SystemExit("GPU preflight found no NVIDIA GPUs; training was not started")

    output_dir = _make_output_dir(args.output_dir, args.run_label)
    usage_path = output_dir / "usage.csv"
    summary_path = output_dir / "summary.json"
    training_log_path = output_dir / "training.log"

    env = os.environ.copy()
    env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    if args.memory_fraction is None:
        env.pop("XLA_PYTHON_CLIENT_MEM_FRACTION", None)
    else:
        env["XLA_PYTHON_CLIENT_MEM_FRACTION"] = str(args.memory_fraction)
    if args.platform_allocator:
        env["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"
        env.pop("TF_GPU_ALLOCATOR", None)
        env.pop("TF_CUDA_MALLOC_ASYNC_SUPPORTED_PREALLOC", None)
    elif args.cuda_malloc_async:
        env.pop("XLA_PYTHON_CLIENT_ALLOCATOR", None)
        env["TF_GPU_ALLOCATOR"] = "cuda_malloc_async"
        env["TF_CUDA_MALLOC_ASYNC_SUPPORTED_PREALLOC"] = "0"
    else:
        env.pop("XLA_PYTHON_CLIENT_ALLOCATOR", None)
        env.pop("TF_GPU_ALLOCATOR", None)
        env.pop("TF_CUDA_MALLOC_ASYNC_SUPPORTED_PREALLOC", None)
    env["PYTHONUNBUFFERED"] = "1"

    allocator_name = (
        "platform"
        if args.platform_allocator
        else "cuda_malloc_async"
        if args.cuda_malloc_async
        else "default on-demand BFC allocator"
    )

    command = _training_command(args)
    run_config = {
        "command": command,
        "checkpoint_dir": str(args.checkpoint_dir.resolve()),
        "target_total_steps": args.target_total_steps,
        "batch_size": args.batch_size,
        "sampling_interval_seconds": args.interval,
        "xla_python_client_preallocate": env["XLA_PYTHON_CLIENT_PREALLOCATE"],
        "xla_python_client_mem_fraction": env.get("XLA_PYTHON_CLIENT_MEM_FRACTION"),
        "allocator": allocator_name,
        "tf_cuda_malloc_async_supported_prealloc": env.get("TF_CUDA_MALLOC_ASYNC_SUPPORTED_PREALLOC"),
        "baseline_gpus": baseline_gpus,
    }
    (output_dir / "run_config.json").write_text(json.dumps(run_config, indent=2) + "\n", encoding="utf-8")

    print(f"MONITOR_OUTPUT_DIR={output_dir}")
    print("JAX_PREALLOCATE=false (the default 75% reservation is disabled)")
    if args.memory_fraction is not None:
        print(f"JAX_MEMORY_FRACTION={args.memory_fraction} (on-demand allocator ceiling, not startup reservation)")
    if args.platform_allocator:
        print("JAX_ALLOCATOR=platform (diagnostic exact-deallocation mode; may be slow)")
    elif args.cuda_malloc_async:
        print("JAX_ALLOCATOR=cuda_malloc_async (growing pool, fixed preallocation disabled)")

    child = subprocess.Popen(
        command,
        cwd=defaults.OPENPI_ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        start_new_session=True,
    )
    if child.stdout is None:
        raise RuntimeError("Training process stdout pipe was not created")
    tee_thread = threading.Thread(target=_tee_output, args=(child.stdout, training_log_path), daemon=True)
    tee_thread.start()

    logical_cpu_count = psutil.cpu_count(logical=True) or 1
    psutil.cpu_percent(None)
    known_processes: dict[int, psutil.Process] = {}
    peaks = {
        "training_process_gpu_mib": 0.0,
        "gpu_device_used_mib": 0.0,
        "gpu_device_delta_from_baseline_mib": 0.0,
        "gpu_util_percent": 0.0,
        "gpu_memory_util_percent": 0.0,
        "training_tree_cpu_percent": 0.0,
        "training_tree_cpu_cores": 0.0,
        "system_cpu_percent": 0.0,
        "training_tree_rss_gib": 0.0,
    }
    baseline_used_by_uuid = {gpu["uuid"].strip(): _number(gpu["memory.used"]) or 0.0 for gpu in baseline_gpus}
    start_time = time.monotonic()

    try:
        with usage_path.open("w", newline="", encoding="utf-8", buffering=1) as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
            writer.writeheader()
            while child.poll() is None:
                sample_started = time.monotonic()
                discovered_processes = _process_tree(child.pid)
                active_processes: dict[int, psutil.Process] = {}
                for discovered_process in discovered_processes:
                    process = known_processes.get(discovered_process.pid, discovered_process)
                    if discovered_process.pid not in known_processes:
                        _prime_cpu_counters([process])
                    active_processes[process.pid] = process
                known_processes = active_processes
                processes = list(active_processes.values())
                pids = {process.pid for process in processes}

                tree_cpu_percent = 0.0
                tree_rss_bytes = 0
                for process in processes:
                    try:
                        tree_cpu_percent += process.cpu_percent(None)
                        tree_rss_bytes += process.memory_info().rss
                    except psutil.Error:
                        continue
                tree_cpu_cores = tree_cpu_percent / 100.0
                system_cpu_percent = psutil.cpu_percent(None)
                tree_cpu_machine_percent = tree_cpu_percent / logical_cpu_count
                tree_rss_gib = tree_rss_bytes / 2**30
                peaks["training_tree_cpu_percent"] = max(peaks["training_tree_cpu_percent"], tree_cpu_machine_percent)
                peaks["training_tree_cpu_cores"] = max(peaks["training_tree_cpu_cores"], tree_cpu_cores)
                peaks["system_cpu_percent"] = max(peaks["system_cpu_percent"], system_cpu_percent)
                peaks["training_tree_rss_gib"] = max(peaks["training_tree_rss_gib"], tree_rss_gib)

                try:
                    gpu_rows = _gpu_rows()
                    process_memory = _process_gpu_memory()
                except (FileNotFoundError, subprocess.CalledProcessError) as exc:
                    print(f"[monitor warning] nvidia-smi sample failed: {exc}", file=sys.stderr)
                    gpu_rows = []
                    process_memory = {}

                timestamp = dt.datetime.now(dt.UTC).astimezone().isoformat(timespec="milliseconds")
                elapsed = time.monotonic() - start_time
                for gpu in gpu_rows:
                    uuid = gpu["uuid"].strip()
                    process_gpu_mib = sum(process_memory.get((uuid, pid), 0.0) for pid in pids)
                    device_used_mib = _number(gpu["memory.used"]) or 0.0
                    device_delta_mib = max(0.0, device_used_mib - baseline_used_by_uuid.get(uuid, 0.0))
                    gpu_util = _number(gpu["utilization.gpu"]) or 0.0
                    memory_util = _number(gpu["utilization.memory"]) or 0.0
                    row = {
                        "timestamp": timestamp,
                        "elapsed_seconds": f"{elapsed:.3f}",
                        "gpu_index": gpu["index"].strip(),
                        "gpu_uuid": uuid,
                        "gpu_name": gpu["name"].strip(),
                        "gpu_total_mib": gpu["memory.total"].strip(),
                        "gpu_device_used_mib": f"{device_used_mib:.1f}",
                        "gpu_device_delta_from_baseline_mib": f"{device_delta_mib:.1f}",
                        "gpu_device_free_mib": gpu["memory.free"].strip(),
                        "training_process_gpu_mib": f"{process_gpu_mib:.1f}",
                        "gpu_util_percent": f"{gpu_util:.1f}",
                        "gpu_memory_util_percent": f"{memory_util:.1f}",
                        "training_tree_cpu_percent": f"{tree_cpu_machine_percent:.2f}",
                        "training_tree_cpu_cores": f"{tree_cpu_cores:.2f}",
                        "system_cpu_percent": f"{system_cpu_percent:.2f}",
                        "training_tree_rss_gib": f"{tree_rss_gib:.3f}",
                        "training_pids": ";".join(str(pid) for pid in sorted(pids)),
                    }
                    writer.writerow(row)
                    peaks["gpu_device_delta_from_baseline_mib"] = max(
                        peaks["gpu_device_delta_from_baseline_mib"], device_delta_mib
                    )
                    if process_gpu_mib > 0:
                        gpu_values = {
                            "training_process_gpu_mib": process_gpu_mib,
                            "gpu_device_used_mib": device_used_mib,
                            "gpu_util_percent": gpu_util,
                            "gpu_memory_util_percent": memory_util,
                        }
                        for name, value in gpu_values.items():
                            peaks[name] = max(peaks[name], value)

                    if process_gpu_mib > 0:
                        print(
                            f"[monitor] t={elapsed:.0f}s gpu={gpu['index'].strip()} "
                            f"process_gpu={process_gpu_mib / 1024:.2f}GiB "
                            f"device_gpu={device_used_mib / 1024:.2f}GiB "
                            f"gpu_util={gpu_util:.0f}% mem_util={memory_util:.0f}% "
                            f"train_cpu={tree_cpu_machine_percent:.1f}%/{tree_cpu_cores:.1f}cores "
                            f"system_cpu={system_cpu_percent:.1f}% rss={tree_rss_gib:.2f}GiB"
                        )

                sleep_seconds = args.interval - (time.monotonic() - sample_started)
                if sleep_seconds > 0:
                    time.sleep(sleep_seconds)
    except KeyboardInterrupt:
        print("\nInterrupt received; forwarding SIGINT to the training process...", file=sys.stderr)
        with contextlib.suppress(ProcessLookupError):
            os.killpg(child.pid, signal.SIGINT)
    finally:
        return_code = child.wait()
        tee_thread.join(timeout=10)

    summary = {
        "training_return_code": return_code,
        "elapsed_seconds": time.monotonic() - start_time,
        "sampling_interval_seconds": args.interval,
        "preallocation_disabled": True,
        "allocator": allocator_name,
        "peak_training_process_gpu_gib": peaks["training_process_gpu_mib"] / 1024,
        "peak_gpu_device_used_gib": peaks["gpu_device_used_mib"] / 1024,
        "peak_gpu_device_delta_from_baseline_gib": peaks["gpu_device_delta_from_baseline_mib"] / 1024,
        "peak_gpu_util_percent": peaks["gpu_util_percent"],
        "peak_gpu_memory_util_percent": peaks["gpu_memory_util_percent"],
        "peak_training_tree_cpu_percent_of_machine": peaks["training_tree_cpu_percent"],
        "peak_training_tree_cpu_cores": peaks["training_tree_cpu_cores"],
        "peak_system_cpu_percent": peaks["system_cpu_percent"],
        "peak_training_tree_rss_gib": peaks["training_tree_rss_gib"],
        "usage_csv": str(usage_path),
        "training_log": str(training_log_path),
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return return_code


if __name__ == "__main__":
    raise SystemExit(main())
