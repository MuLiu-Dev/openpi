# CRUZR S2 joint-action workflow

Use this path only for archives containing the 22-dimensional
`upper_body_joint_gripper_action_v1` controller-position target. It is not interchangeable with the 13-dimensional VR
command schema in the main [CRUZR guide](README.md).

## Extract and package

```bash
source /opt/ros/humble/setup.bash
source /path/to/cruzr_messages/install/setup.bash

python3 examples/cruzr_s2/extract_joint_staging.py \
  --raw-root /path/to/raw/cruzr_s2_joint_actions \
  --output /path/to/processed/cruzr_s2_joint_staging_v1

export HF_LEROBOT_HOME=/path/to/lerobot

uv run examples/cruzr_s2/pack_joint_lerobot_v21.py \
  --staging-root /path/to/processed/cruzr_s2_joint_staging_v1 \
  --repo-id local/cruzr_s2_pick_and_place_bottle_joints_v21_20260820 \
  --output "$HF_LEROBOT_HOME/local/cruzr_s2_pick_and_place_bottle_joints_v21_20260820"
```

## Statistics, validation, and training

```bash
uv run examples/cruzr_s2/train_pi05_joints.py compute-stats \
  --lerobot-home "$HF_LEROBOT_HOME"

uv run examples/cruzr_s2/train_pi05_joints.py check-data \
  --lerobot-home "$HF_LEROBOT_HOME"

XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 \
uv run examples/cruzr_s2/train_pi05_joints.py train \
  --lerobot-home "$HF_LEROBOT_HOME" \
  --exp-name cruzr-s2-joint22-baseline
```

The input state has 22 canonical joints plus two measured gripper positions. The action output retains all 22
controller targets; OpenPI padding is removed before commands leave the policy.
