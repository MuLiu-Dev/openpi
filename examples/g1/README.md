# Unitree G1 fine-tuning

This directory contains two dataset-generation workflows. Use the v3 path for current LeRobot v3 datasets; retain the
v2.1 path only for existing converted datasets.

## LeRobot v3 workflow

Set paths for your machine and run from the repository root:

```bash
export HF_LEROBOT_HOME=/path/to/lerobot

uv run examples/g1/v3/openpi_g1_v3_train.py compute-stats \
  --lerobot-home "$HF_LEROBOT_HOME" \
  --repo-id local/g1_pick_up_tube_left_v3

uv run examples/g1/v3/openpi_g1_v3_train.py validate \
  --lerobot-home "$HF_LEROBOT_HOME" \
  --repo-id local/g1_pick_up_tube_left_v3 \
  --overwrite

uv run examples/g1/v3/openpi_g1_v3_train.py train \
  --lerobot-home "$HF_LEROBOT_HOME" \
  --repo-id local/g1_pick_up_tube_left_v3 \
  --exp-name g1-v3-baseline
```

The adapter maps `head`, `left_wrist`, and `right_wrist` video keys to OpenPI's three image slots. State and action are
16-dimensional and are padded to the model dimension by the normal OpenPI transform pipeline. Prompts come from the v3
`meta/tasks.parquet` table.

Dataset-dependent adapter checks are marked `manual` and skip automatically when their configured dataset is absent:

```bash
G1_V3_TEST_DATASET=/path/to/dataset \
  uv run python examples/g1/v3/test_v3_adapter.py
```

## LeRobot v2.1 workflow

Convert a MotrixSim raw dataset first when needed:

```bash
uv run examples/g1/convert_raw_to_lerobot_v21.py \
  --raw-root /path/to/raw/g1_episodes \
  --repo-id local/g1_pick_up_tube_left_v21 \
  --output "$HF_LEROBOT_HOME/local/g1_pick_up_tube_left_v21"
```

`openpi_g1_train.py` is the primary v2.1 training entry point. Use `--help` for the complete option list:

```bash
uv run examples/g1/openpi_g1_train.py --help
```

The continuation and monitor scripts capture recovery procedures used by earlier experiments. Their defaults are
repository-relative, but pass explicit dataset and checkpoint paths for a new run. See
[weight-only continuation](README_continue_10k_from_params.md) and [full-state resume](README_resume_10k.md).

## Files not published

Normalization assets, Orbax checkpoints, monitoring CSV/log files, evaluation workspaces, and local backup files are
excluded by the repository `.gitignore`.
