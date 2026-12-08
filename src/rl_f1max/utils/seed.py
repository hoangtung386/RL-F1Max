"""Deterministic random seeding across Python, NumPy, and PyTorch."""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def seed_everything(seed: int, deterministic_cuda: bool = False) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible experiments.

    Args:
        seed: Non-negative integer random seed.
        deterministic_cuda: If True, enforce deterministic cuDNN kernels (slower).
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic_cuda and hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
