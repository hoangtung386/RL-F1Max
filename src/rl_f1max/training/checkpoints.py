"""Model checkpoint persistence with experiment metadata."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn


def save_checkpoint(
    model: nn.Module,
    path: str | Path,
    *,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Save model weights together with reproducibility metadata.

    Args:
        model: PyTorch module whose ``state_dict`` is saved.
        path: Destination ``.pt`` file path.
        metadata: Optional metadata dictionary (seed, fold, epoch, OOF Fmax).

    Returns:
        Path to the written checkpoint.
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": model.state_dict(),
        "metadata": metadata or {},
    }
    torch.save(payload, out_path)
    return out_path


def load_checkpoint(
    model: nn.Module,
    path: str | Path,
    *,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Load saved weights into ``model`` and return stored metadata.

    Args:
        model: Target PyTorch module with matching architecture.
        path: Path to saved ``.pt`` checkpoint.
        map_location: Device to map tensors onto.

    Returns:
        Metadata dictionary stored inside the checkpoint.
    """
    payload = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(payload["state_dict"])
    return dict(payload.get("metadata", {}))
