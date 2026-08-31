# G1 weight-only continuation for 10k steps

Use this workflow instead of the full-state resume, whose Orbax restore became
pathologically slow on the large Adam tensors.

From the OpenPI repository root:

```bash
.venv/bin/python examples/g1/run_g1_continue_10k_from_params_monitored.py
```

The run loads learned weights from:

```text
checkpoints/pi05_g1_pick_up_tube_left/
  g1-pick-up-tube-left-place-box-retry-20260805/29999/params
```

It writes new checkpoints to:

```text
checkpoints/pi05_g1_pick_up_tube_left/
  g1-pick-up-tube-left-place-box-retry-20260805-params-continue-10k-on-demand-95-v4
```

Training settings remain batch size 4, full-parameter AdamW, EMA decay 0.999,
and the same data/transforms. Because optimizer state is intentionally not
restored, the new local step range is 0 through 9,999. The learning rate is held
at `5e-6`, matching the terminal learning rate of the original 30k schedule,
with no new warmup.

JAX preallocation is disabled. The on-demand BFC allocator is allowed to grow
to at most 95% of device memory, avoiding its implicit 75% ceiling without
reserving 95% at startup. Resource logs are written beneath
To avoid host-memory spikes from serializing the large Adam state, this
weight-only continuation saves EMA/inference parameters and assets, but not
optimizer state. Resource logs are written beneath
`monitor_logs/g1-params-continue-10k-on-demand-95-v4-<timestamp>/`.
