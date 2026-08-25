#!/usr/bin/env python3
"""Run the G1 OpenPI workflow with PyAV video decoding.

OpenPI's LeRobot v2.1 dependency can select TorchCodec automatically.  This
server has PyAV (used by the conversion) but intentionally has no system
TorchCodec/FFmpeg shared-library installation, so force the compatible backend
before the OpenPI data loader is created.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys


def _set_lerobot_home_from_cli() -> None:
    try:
        index = sys.argv.index("--lerobot-home")
        value = sys.argv[index + 1]
    except (ValueError, IndexError) as exc:
        raise SystemExit("--lerobot-home PATH is required") from exc
    os.environ["HF_LEROBOT_HOME"] = str(Path(value).resolve())


def _force_pyav() -> None:
    import lerobot.common.datasets.lerobot_dataset as lerobot_dataset

    original_init = lerobot_dataset.LeRobotDataset.__init__

    def pyav_init(self, *args, **kwargs):
        kwargs.setdefault("video_backend", "pyav")
        original_init(self, *args, **kwargs)

    lerobot_dataset.LeRobotDataset.__init__ = pyav_init


if __name__ == "__main__":
    _set_lerobot_home_from_cli()
    _force_pyav()
    import openpi_g1_finetune as entry

    entry._g1._compute_norm_stats = entry._compute_norm_stats
    entry._g1.main()
