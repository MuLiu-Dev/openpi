# JAX robot-training workflows

This fork keeps the upstream OpenPI model and training stack intact and adds robot-specific entry points under
`examples/`. Datasets, normalization assets, checkpoints, logs, evaluation outputs, and machine-specific deployment
configuration are local artifacts; they are excluded by `.gitignore`.

## Repository map

| Path | Purpose |
| --- | --- |
| `examples/g1/` | Unitree G1 LeRobot v2.1 and v3 training workflows |
| `examples/cruzr_s2/` | CRUZR S2 extraction, conversion, and training workflows |
| `examples/g1/convert_raw_to_lerobot_v21.py` | G1 MotrixSim raw-to-LeRobot v2.1 conversion |
| `scripts/train.py` | Upstream JAX training loop with the checkpoint memory option wired in |
| `src/openpi/training/checkpoints.py` | Orbax save/restore and configurable write concurrency |

Historical run directories such as `checkpoints-v3/`, `runs/`, `monitor_logs/`, and `eval_workspace_*` are not source
code. Keep them outside Git; publish selected model artifacts with Git LFS or a model registry only after checking their
license and data provenance.

## Environment

The upstream requirements still apply: Ubuntu 22.04, Python 3.11, `uv`, and a supported NVIDIA GPU for training.

```bash
git submodule update --init --recursive
GIT_LFS_SKIP_SMUDGE=1 uv sync --frozen
GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .
```

Before a long run, verify the selected workflow with its data-check or validation command. Both robot guides use
explicit command-line paths, so no checkout-specific `/home/...` path is required.

## Orbax checkpoint write throttling

Full fine-tuning produces a large optimizer state. On hosts with limited RAM, set
`TrainConfig.checkpoint_save_concurrent_gb` to a positive integer. The value is passed to Orbax's supported
`PyTreeCheckpointHandler.save_concurrent_gb` option, and outer asynchronous checkpointing is disabled for that manager.
`None` preserves upstream behavior.

```python
from openpi.training.config import TrainConfig

config = TrainConfig(
    name="my_robot_pi05",
    exp_name="baseline",
    checkpoint_save_concurrent_gb=8,
    # model=..., data=..., weight_loader=...
)
```

This setting throttles Orbax writes; it is not a strict cap on total process RAM or device-to-host staging. Always
validate checkpoint restore and measure the target machine before relying on a long run.

## Pre-push checks

```bash
uv run ruff check .
uv run ruff format --check .
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run pytest --strict-markers -m "not manual"
git diff --check
git status --short
```

The `PYTEST_DISABLE_PLUGIN_AUTOLOAD` setting prevents unrelated system-wide ROS pytest plugins from being imported into
the Python 3.11 project environment.
