#!/usr/bin/env python3
"""Launch the weight-only G1 10k continuation with resource monitoring."""

from __future__ import annotations

from pathlib import Path
import sys

import g1_continue_10k_from_params_config as defaults
import run_g1_resume_10k_monitored as monitor


def main() -> int:
    trainer = Path(__file__).with_name("openpi_g1_continue_10k_from_params.py")
    # Put workflow defaults before user arguments so explicit CLI values later
    # in argv can still override them.
    sys.argv = [
        sys.argv[0],
        "--trainer-script",
        str(trainer),
        "--run-label",
        "g1-params-continue-10k-on-demand-95-v4",
        "--memory-fraction",
        "0.95",
        "--checkpoint-dir",
        str(defaults.SOURCE_EXPERIMENT_DIR),
        "--target-total-steps",
        str(defaults.NUM_TRAIN_STEPS),
        *sys.argv[1:],
    ]
    return monitor.main()


if __name__ == "__main__":
    raise SystemExit(main())
