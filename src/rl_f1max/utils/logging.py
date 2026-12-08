"""Structured logging and reproducibility manifest writing."""

from __future__ import annotations

import json
import logging
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch


def get_logger(name: str = "rl_f1max", level: int = logging.INFO) -> logging.Logger:
    """Return a configured console logger without duplicate handlers.

    Args:
        name: Logger name.
        level: Logging threshold level.

    Returns:
        Configured Logger instance.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def _git_info() -> dict[str, Any]:
    """Return current git commit hash and dirty status if available."""
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], stderr=subprocess.DEVNULL, text=True
            ).strip()
        )
        return {"git_commit": commit, "git_dirty": dirty}
    except (OSError, subprocess.SubprocessError):
        return {"git_commit": "unknown", "git_dirty": None}


def write_run_manifest(
    run_dir: str | Path,
    *,
    experiment_name: str,
    seed: int,
    config: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> Path:
    """Write a reproducibility manifest JSON into an experiment directory.

    Args:
        run_dir: Output directory for the run.
        experiment_name: Name of the experiment or pipeline stage.
        seed: Random seed used for the run.
        config: Resolved configuration dictionary.
        extra: Optional additional metadata (e.g., tuning trial count, metrics).

    Returns:
        Path to the saved ``manifest.json`` file.
    """
    out_dir = Path(run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "experiment_name": experiment_name,
        "seed": seed,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        **_git_info(),
        "config": config,
    }
    if extra:
        payload["extra"] = extra

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return manifest_path
