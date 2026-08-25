# CRUZR S2 pi0.5 fine-tuning

This workflow converts recorded CRUZR S2 episodes into LeRobot v2.1 and fine-tunes the JAX pi0.5 model. Raw archives
are read-only throughout the conversion. Choose exactly one action schema:

- `train_pi05.py`: 13-dimensional right-hand VR commands.
- `train_pi05_joints.py`: 22-dimensional controller joint-position targets; see [joint workflow](README_JOINTS.md).

## 1. Extract a staging dataset

Extraction requires ROS 2 Humble and the CRUZR custom message workspace. Run it in the ROS Python 3.10 environment:

```bash
source /opt/ros/humble/setup.bash
source /path/to/cruzr_messages/install/setup.bash

python3 examples/cruzr_s2/extract_staging.py \
  --raw-root /path/to/raw/cruzr_s2_pick_place \
  --output /path/to/processed/cruzr_s2_staging_v1
```

Use `--validate-only` before extraction when auditing a new archive.

## 2. Package LeRobot v2.1

Run the packaging step in the OpenPI Python 3.11 environment:

```bash
export HF_LEROBOT_HOME=/path/to/lerobot

uv run examples/cruzr_s2/pack_lerobot_v21.py \
  --staging-root /path/to/processed/cruzr_s2_staging_v1 \
  --repo-id local/cruzr_s2_pick_and_place_bottle_v21 \
  --output "$HF_LEROBOT_HOME/local/cruzr_s2_pick_and_place_bottle_v21"
```

The packer refuses to overwrite an existing output and validates the resulting dataset before completing.

## 3. Compute statistics and check data

```bash
uv run examples/cruzr_s2/train_pi05.py compute-stats \
  --lerobot-home "$HF_LEROBOT_HOME"

uv run examples/cruzr_s2/train_pi05.py check-data \
  --lerobot-home "$HF_LEROBOT_HOME"
```

The default base weights are loaded from `gs://openpi-assets/checkpoints/pi05_base/params`. Pass
`--base-checkpoint /path/to/params` for an existing local copy.

## 4. Train

```bash
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 \
uv run examples/cruzr_s2/train_pi05.py train \
  --lerobot-home "$HF_LEROBOT_HOME" \
  --exp-name cruzr-s2-vr13-baseline
```

The default configuration uses full-parameter JAX fine-tuning, disables Weights & Biases, and sets Orbax's checkpoint
write-concurrency limit to 8GB. Datasets, assets, checkpoints, run logs, and robot deployment configuration are excluded
from Git.
