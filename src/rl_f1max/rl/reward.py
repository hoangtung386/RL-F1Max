"""Vectorized per-protein IA-weighted F1 reward with optional True Path Rule."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def compute_per_protein_ia_f1(
    probs: np.ndarray,
    thresholds: np.ndarray | float,
    truth_topk: np.ndarray,
    topk_ia_weights: np.ndarray,
    *,
    full_gt_weights: np.ndarray | None = None,
    sub_ancestor_closure: sp.csr_matrix | None = None,
    use_tpr: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-protein IA-weighted F1 rewards and coverage flags without Python loops.

    Args:
        probs: Predicted probabilities of shape ``(B, K)``.
        thresholds: Threshold array broadcastable to ``(B, K)`` (or scalar).
        truth_topk: Propagated boolean ground-truth matrix on top-K terms, shape ``(B, K)``.
        topk_ia_weights: Non-negative IA weights aligned to top-K columns, shape ``(K,)``.
        full_gt_weights: Optional precomputed total ground-truth IA weight per protein
            over the full ontology (terms outside top-K still penalize recall).
        sub_ancestor_closure: Sparse CSR ancestor-closure matrix of shape ``(K, K)``
            restricted to the top-K vocabulary. Used when ``use_tpr=True``.
        use_tpr: If True and ``sub_ancestor_closure`` is provided, propagate binary
            predictions to all ancestors inside top-K before computing weights.

    Returns:
        Tuple ``(f1_per_protein, has_prediction)`` where ``f1_per_protein`` is a float32
        array of shape ``(B,)`` and ``has_prediction`` is a boolean array of shape ``(B,)``.
    """
    p = np.asarray(probs, dtype=np.float32)
    t = np.asarray(thresholds, dtype=np.float32)
    truth = np.asarray(truth_topk, dtype=bool)
    w = np.asarray(topk_ia_weights, dtype=np.float64)

    pred_bool = p >= t
    if use_tpr and sub_ancestor_closure is not None:
        pred_sparse = sp.csr_matrix(pred_bool.astype(np.float32))
        prop = (pred_sparse @ sub_ancestor_closure).toarray() > 0.0
        pred_bool = prop

    pred_weight = pred_bool.astype(np.float64) @ w
    tp_weight = (pred_bool & truth).astype(np.float64) @ w
    gt_weight = (
        np.asarray(full_gt_weights, dtype=np.float64)
        if full_gt_weights is not None
        else truth.astype(np.float64) @ w
    )

    has_pred = pred_weight > 0.0
    has_gt = gt_weight > 0.0

    precision = np.divide(tp_weight, pred_weight, out=np.zeros_like(tp_weight), where=has_pred)
    recall = np.divide(tp_weight, gt_weight, out=np.zeros_like(tp_weight), where=has_gt)
    denom = precision + recall
    f1 = np.divide(2.0 * precision * recall, denom, out=np.zeros_like(denom), where=denom > 0.0)
    return f1.astype(np.float32), has_pred
