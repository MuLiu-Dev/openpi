"""Defaults for resuming the G1 pi0.5 v3 run on g1_pick_up_tube_left_v3_292.

Target: 10k more optimizer steps from the source 29000 checkpoint.
"""

from __future__ import annotations

import os
from pathlib import Path

OPENPI_ROOT = Path(__file__).resolve().parents[3]

# Matches the existing source checkpoint config directory.
CONFIG_NAME = "pi05_g1_pick_up_tube_left_v3"
# New, independent experiment directory (sibling of the source exp_name).
EXPERIMENT_NAME = "g1-pick-up-tube-left-v3-292-finetune"
# New dataset (v3_292) trained from now on.
REPO_ID = "local/g1_pick_up_tube_left_v3_292"

# These defaults are portable and may be overridden by environment variables
# or command-line flags.
LEROBOT_HOME = Path(os.environ.get("HF_LEROBOT_HOME", OPENPI_ROOT.parent / "data" / "lerobot")).expanduser()
ASSETS_BASE_DIR = Path(os.environ.get("OPENPI_ASSETS_DIR", OPENPI_ROOT / "assets")).expanduser()
CHECKPOINT_BASE_DIR = Path(os.environ.get("OPENPI_CHECKPOINTS_DIR", OPENPI_ROOT / "checkpoints")).expanduser()

CHECKPOINT_DIR = CHECKPOINT_BASE_DIR / CONFIG_NAME / EXPERIMENT_NAME
SOURCE_EXPERIMENT_NAME = "g1-pick-up-tube-left-v3"
SOURCE_CHECKPOINT_DIR = CHECKPOINT_BASE_DIR / CONFIG_NAME / SOURCE_EXPERIMENT_NAME

# The source directory is named 29000; train_state has completed 29_000
# optimizer steps. With TARGET_TOTAL_STEPS = 39_000 we add exactly 10_000
# more optimizer steps after restoring the train_state.
SOURCE_CHECKPOINT_STEP = 29_000
TARGET_TOTAL_STEPS = 39_000

BATCH_SIZE = 4
NUM_WORKERS = 2
SAVE_INTERVAL = 1_000
KEEP_PERIOD = 5_000
MONITOR_INTERVAL_SECONDS = 1.0
MONITOR_OUTPUT_BASE_DIR = OPENPI_ROOT / "monitor_logs"
