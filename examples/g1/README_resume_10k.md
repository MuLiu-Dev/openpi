# G1 continuation from 30k to 40k

This workflow performs a true continuation of
`g1-pick-up-tube-left-place-box-retry-20260805`. It restores the model,
AdamW optimizer, EMA parameters, and step counter from the latest checkpoint,
then trains until the state reaches 40,000 completed optimizer steps.

Run from the OpenPI repository root:

```bash
.venv/bin/python examples/g1/run_g1_resume_10k_monitored.py
```

The monitor forces:

```text
XLA_PYTHON_CLIENT_PREALLOCATE=false
```

It also removes `XLA_PYTHON_CLIENT_MEM_FRACTION`, so the reported process GPU
memory is not JAX's default 75% startup reservation.

The terminal prints live samples. Each run creates a timestamped directory
under `monitor_logs/` containing:

- `usage.csv`: one row per GPU per sample, including training-process GPU
  memory, whole-device memory, GPU compute utilization, GPU memory-controller
  utilization, training-process-tree CPU usage, system CPU usage, and host RSS.
- `summary.json`: peak values and the training return code.
- `training.log`: complete trainer output.
- `run_config.json`: the exact command, allocator mode, and GPU baseline.

The most useful value for deciding whether another GPU can hold the job is
`peak_training_process_gpu_gib` in `summary.json`. Leave safety margin for the
driver and machine-specific kernels.

For a slower diagnostic that deallocates device buffers immediately, use:

```bash
.venv/bin/python examples/g1/run_g1_resume_10k_monitored.py --platform-allocator --interval 0.2
```

The default run uses JAX's normal allocator in on-demand mode. That is the
recommended measurement for practical GPU capacity. The platform allocator is
primarily useful for studying live allocations and can substantially reduce
training performance.

By default, checkpoints are saved at step 35,000 and the final step 39,999.
`keep_period=1` preserves every pre-existing checkpoint, including 29,999.
Each additional full checkpoint is approximately 42 GiB.

Pressing Ctrl-C forwards SIGINT to the trainer. Orbax may need time to finish
an in-progress asynchronous checkpoint operation before the process exits.
