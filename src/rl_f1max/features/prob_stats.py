"""Vectorized summary statistics of per-protein predicted probability vectors."""

from __future__ import annotations

import numpy as np


def extract_prob_stats(
    probs: np.ndarray,
    *,
    depth_bins: np.ndarray | None = None,
    n_depth_bins: int = 4,
    top_k: tuple[int, ...] = (1, 5, 10, 20, 50),
    thresholds: tuple[float, ...] = (0.1, 0.3, 0.5, 0.7),
    eps: float = 1e-7,
) -> np.ndarray:
    """Compute per-protein summary statistics from base-model probabilities.

    Args:
        probs: Predicted probabilities of shape ``(n_proteins, n_terms)``.
        depth_bins: Optional integer array of shape ``(n_terms,)`` mapping each
            term to a depth bin in ``0 .. n_depth_bins - 1``.
        n_depth_bins: Total number of depth bins when ``depth_bins`` is provided.
        top_k: Rank positions whose top-k mean probabilities are extracted.
        thresholds: Probability cutoffs for counting confident predictions.
        eps: Numerical clipping constant for binary entropy.

    Returns:
        Float32 feature matrix of shape ``(n_proteins, n_features)``.
    """
    p = np.asarray(probs, dtype=np.float32)
    if p.ndim != 2:
        raise ValueError("probs must be a 2-D array of shape (n_proteins, n_terms)")
    n_proteins, n_terms = p.shape
    clipped = np.clip(p, eps, 1.0 - eps)

    # Sort descending once to extract top-k means and quantiles.
    sorted_p = np.sort(p, axis=1)[:, ::-1]
    feats: list[np.ndarray] = []

    for k in top_k:
        k_eff = min(k, n_terms)
        feats.append(sorted_p[:, :k_eff].mean(axis=1, keepdims=True))

    # Binary entropy per term, summed and averaged per protein.
    entropy = -(clipped * np.log(clipped) + (1.0 - clipped) * np.log(1.0 - clipped))
    feats.append(entropy.mean(axis=1, keepdims=True))
    feats.append(entropy.sum(axis=1, keepdims=True))

    # Global moments and expected positive count.
    feats.append(p.sum(axis=1, keepdims=True))
    feats.append(p.mean(axis=1, keepdims=True))
    feats.append(p.std(axis=1, keepdims=True))
    feats.append(sorted_p[:, :1])  # max probability

    # Counts above confidence cutoffs (normalized and raw log1p).
    for thr in thresholds:
        count = (p >= thr).sum(axis=1, keepdims=True).astype(np.float32)
        feats.append(np.log1p(count))

    # Per-depth-bin statistics so the policy can differentiate shallow vs deep terms.
    if depth_bins is not None:
        bins = np.asarray(depth_bins, dtype=np.int64)
        for b in range(n_depth_bins):
            mask = bins == b
            if np.any(mask):
                sub = p[:, mask]
                feats.append(sub.mean(axis=1, keepdims=True))
                feats.append(sub.max(axis=1, keepdims=True))
                feats.append(np.log1p(sub.sum(axis=1, keepdims=True)))
            else:
                zeros = np.zeros((n_proteins, 3), dtype=np.float32)
                feats.append(zeros)

    return np.concatenate(feats, axis=1).astype(np.float32)
