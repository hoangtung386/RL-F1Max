"""Convert dynamic per-protein/per-term thresholds into calibrated GO scores."""

from __future__ import annotations

import numpy as np

from rl_f1max.data.go_graph import GOGraph


def _logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Compute numerically stable log-odds ``log(p / (1 - p))``."""
    clipped = np.clip(p, eps, 1.0 - eps)
    return np.log(clipped / (1.0 - clipped))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Compute numerically stable logistic sigmoid."""
    clipped = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def thresholds_to_scores(
    probs: np.ndarray,
    thresholds: np.ndarray | float,
    *,
    temperature: float = 1.0,
    eps: float = 1e-6,
) -> np.ndarray:
    """Transform base probabilities and dynamic thresholds into calibrated scores.

    Implements:
        ``s'_{ik} = sigmoid((logit(p_{ik}) - logit(tau_{ik})) / T)``

    so that a global cutoff of ``0.5`` on ``s'`` is exactly equivalent to the
    dynamic decision rule ``p_{ik} >= tau_{ik}``.

    Args:
        probs: Base-model probabilities of shape ``(n_proteins, n_terms)``.
        thresholds: Scalar, 1-D ``(n_terms,)`` / ``(n_proteins, 1)``, or 2-D
            ``(n_proteins, n_terms)`` threshold values in ``(0, 1)``.
        temperature: Positive temperature scaling parameter ``T``.
        eps: Clipping constant preventing infinite logits at 0 and 1.

    Returns:
        Calibrated float32 score matrix of shape ``(n_proteins, n_terms)`` in ``(0, 1)``.
    """
    if temperature <= 0.0:
        raise ValueError("temperature must be strictly positive")
    p = np.asarray(probs, dtype=np.float64)
    tau = np.asarray(thresholds, dtype=np.float64)
    shifted = (_logit(p, eps=eps) - _logit(tau, eps=eps)) / float(temperature)
    return _sigmoid(shifted).astype(np.float32)


def calibrate_and_propagate(
    probs: np.ndarray,
    thresholds: np.ndarray | float,
    graph: GOGraph,
    topk_graph_indices: np.ndarray,
    *,
    temperature: float = 1.0,
    eps: float = 1e-6,
) -> np.ndarray:
    """Convert dynamic thresholds into scores and apply True Path Rule max-propagation.

    Args:
        probs: Base-model probabilities of shape ``(n_proteins, K)``.
        thresholds: Dynamic thresholds broadcastable to ``(n_proteins, K)``.
        graph: Gene Ontology DAG.
        topk_graph_indices: Ancestor-closed node indices for the ``K`` columns.
        temperature: Positive calibration temperature ``T``.
        eps: Clipping constant for logits.

    Returns:
        True-Path-consistent float32 scores ready for :func:`weighted_fmax`.
    """
    calibrated = thresholds_to_scores(probs, thresholds, temperature=temperature, eps=eps)
    return graph.propagate_max(calibrated, topk_graph_indices)
