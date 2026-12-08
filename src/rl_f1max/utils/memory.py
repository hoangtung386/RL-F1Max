"""Memory monitoring and cleanup helpers for low-VRAM / low-RAM hardware."""

from __future__ import annotations

import gc
import resource

import torch


def cleanup_memory() -> None:
    """Trigger garbage collection and clear cached CUDA memory between folds."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def get_memory_usage_mb() -> dict[str, float]:
    """Return current peak process RSS and CUDA memory allocation in megabytes.

    Returns:
        Dictionary with ``rss_peak_mb`` and ``cuda_allocated_mb``.
    """
    # On Linux, ru_maxrss is reported in kilobytes.
    rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    cuda_mb = float(torch.cuda.memory_allocated() / (1024**2)) if torch.cuda.is_available() else 0.0
    return {
        "rss_peak_mb": round(rss_kb / 1024.0, 2),
        "cuda_allocated_mb": round(cuda_mb, 2),
    }
