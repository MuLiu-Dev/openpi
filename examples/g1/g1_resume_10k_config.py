"""Defaults for continuing the G1 tube-pick run from 30k to 40k steps."""

from __future__ import annotations

from pathlib import Path

OPENPI_ROOT = Path(__file__).resolve().parents[2]

CONFIG_NAME = "pi05_g1_pick_up_tube_left"
EXPERIMENT_NAME = "g1-pick-up-tube-left-place-box-retry-20260805"
REPO_ID = "local/g1_pick_up_tube_left_v21"
PROMPT = "pick up the test tube with the left hand"

LEROBOT_HOME = OPENPI_ROOT.parent / "data" / "lerobot"
ASSETS_BASE_DIR = OPENPI_ROOT / "assets"
CHECKPOINT_DIR = OPENPI_ROOT / "checkpoints" / CONFIG_NAME / EXPERIMENT_NAME

# The saved directory is named 29999, while its train_state has completed 30,000
# optimizer steps. The OpenPI loop uses an exclusive upper bound, so 40,000 adds
# exactly 10,000 optimizer steps after restoring that state.
SOURCE_CHECKPOINT_STEP = 29_999
TARGET_TOTAL_STEPS = 40_000

BATCH_SIZE = 4
NUM_WORKERS = 2
SAVE_INTERVAL = 5_000
MONITOR_INTERVAL_SECONDS = 1.0
MONITOR_OUTPUT_BASE_DIR = OPENPI_ROOT / "monitor_logs"
