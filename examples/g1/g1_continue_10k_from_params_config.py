"""Defaults for a fresh 10k optimizer run initialized from the 30k weights."""

from __future__ import annotations

from pathlib import Path

OPENPI_ROOT = Path(__file__).resolve().parents[2]

CONFIG_NAME = "pi05_g1_pick_up_tube_left"
SOURCE_EXPERIMENT_NAME = "g1-pick-up-tube-left-place-box-retry-20260805"
OUTPUT_EXPERIMENT_NAME = f"{SOURCE_EXPERIMENT_NAME}-params-continue-10k-on-demand-95-v4"
REPO_ID = "local/g1_pick_up_tube_left_v21"
PROMPT = "pick up the test tube with the left hand"

LEROBOT_HOME = OPENPI_ROOT.parent / "data" / "lerobot"
ASSETS_BASE_DIR = OPENPI_ROOT / "assets"
CHECKPOINT_BASE_DIR = OPENPI_ROOT / "checkpoints"
SOURCE_EXPERIMENT_DIR = CHECKPOINT_BASE_DIR / CONFIG_NAME / SOURCE_EXPERIMENT_NAME
SOURCE_CHECKPOINT_STEP = 29_999
SOURCE_PARAMS_DIR = SOURCE_EXPERIMENT_DIR / str(SOURCE_CHECKPOINT_STEP) / "params"
OUTPUT_EXPERIMENT_DIR = CHECKPOINT_BASE_DIR / CONFIG_NAME / OUTPUT_EXPERIMENT_NAME

# This is a new optimizer run, so its local step range is 0..9999. It uses the
# terminal learning rate from the original 30k schedule without a new warmup.
NUM_TRAIN_STEPS = 10_000
LEARNING_RATE = 5e-6
BATCH_SIZE = 4
NUM_WORKERS = 2
SAVE_INTERVAL = 5_000
