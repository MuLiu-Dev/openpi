#!/usr/bin/env python3
"""Final G1 pi0.5 validation entry point for this OpenPI checkout layout."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import openpi_g1_finetune_pyav as _pyav


def _register_openpi_train_module() -> None:
    """Expose this checkout's ``scripts/train.py`` at OpenPI's expected import path."""
    train_script = Path(__file__).resolve().parents[2] / "scripts" / "train.py"
    spec = importlib.util.spec_from_file_location("openpi.training.train", train_script)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load OpenPI training script: {train_script}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    import openpi.training

    openpi.training.train = module


if __name__ == "__main__":
    _pyav._set_lerobot_home_from_cli()
    _pyav._force_pyav()
    _register_openpi_train_module()

    import openpi_g1_finetune as entry
    from openpi_g1_finetune_pyav_repack_prompt import _add_g1_repack_transform
    from openpi_g1_finetune_ready import _validate_batch

    _add_g1_repack_transform()
    entry._g1._compute_norm_stats = entry._compute_norm_stats
    entry._g1._validate_norm_stats = _validate_batch
    entry._g1.main()
