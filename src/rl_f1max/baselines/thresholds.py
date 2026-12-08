"""Post-hoc threshold baselines: Global, Per-class, and Per-depth thresholds."""

from __future__ import annotations

import numpy as np

from rl_f1max.data.go_graph import GOGraph
from rl_f1max.evaluation.fmax import DEFAULT_THRESHOLDS, weighted_fmax
from rl_f1max.rl.calibration import calibrate_and_propagate


def fit_global_threshold(
    oof_probs: np.ndarray,
    truth_topk: np.ndarray,
    topk_ia_weights: np.ndarray,
    graph: GOGraph,
    topk_graph_indices: np.ndarray,
    *,
    full_gt_weights: np.ndarray | None = None,
    thresholds: np.ndarray = DEFAULT_THRESHOLDS,
) -> float:
    """Find the single global threshold maximizing OOF IA-weighted Fmax.

    Args:
        oof_probs: Out-of-fold probabilities of shape ``(N, K)``.
        truth_topk: Propagated boolean ground truth on top-K terms ``(N, K)``.
        topk_ia_weights: IA weights aligned to top-K columns.
        graph: GO DAG for True Path Rule max-propagation.
        topk_graph_indices: Ancestor-closed node indices for top-K columns.
        full_gt_weights: Optional full ground-truth IA weights per protein.
        thresholds: Candidate threshold grid.

    Returns:
        Optimal global threshold scalar in ``(0, 1)``.
    """
    propagated = graph.propagate_max(oof_probs, topk_graph_indices)
    res = weighted_fmax(
        propagated,
        truth_topk,
        topk_ia_weights,
        thresholds=thresholds,
        gt_weights=full_gt_weights,
    )
    return float(res.threshold)


def fit_per_class_thresholds(
    oof_probs: np.ndarray,
    truth_topk: np.ndarray,
    *,
    global_threshold: float,
    tau_min: float = 0.05,
    tau_max: float = 0.95,
    grid_step: float = 0.02,
    shrinkage_strength: float = 25.0,
    min_positives: int = 15,
    max_delta: float = 0.20,
) -> np.ndarray:
    """Fit regularized per-class thresholds optimizing per-term F1 on OOF data.

    Rare terms are shrunk smoothly toward ``global_threshold`` and clipped to a
    trust region ``[global_threshold - max_delta, global_threshold + max_delta]``
    so noisy leaf thresholds do not inflate ancestor scores under True Path Rule.

    Args:
        oof_probs: Out-of-fold probabilities of shape ``(N, K)``.
        truth_topk: Propagated boolean ground truth ``(N, K)``.
        global_threshold: Fallback/prior threshold from :func:`fit_global_threshold`.
        tau_min: Minimum allowed threshold.
        tau_max: Maximum allowed threshold.
        grid_step: Grid resolution between ``tau_min`` and ``tau_max``.
        shrinkage_strength: Empirical-Bayes prior weight ``m`` toward ``global_threshold``.
        min_positives: Minimum positive count before departing from ``global_threshold``.
        max_delta: Maximum allowed deviation from ``global_threshold``.

    Returns:
        Float32 array of shape ``(K,)`` containing one threshold per top-K term.
    """
    p = np.asarray(oof_probs, dtype=np.float32)
    y = np.asarray(truth_topk, dtype=bool)
    grid = np.arange(tau_min, tau_max + 1e-9, grid_step, dtype=np.float32)
    n_terms = p.shape[1]

    pos_counts = y.sum(axis=0).astype(np.float64)
    best_f1 = np.full(n_terms, -1.0, dtype=np.float64)
    best_tau = np.full(n_terms, global_threshold, dtype=np.float64)

    for tau in grid:
        pred = p >= tau
        tp = (pred & y).sum(axis=0).astype(np.float64)
        pred_cnt = pred.sum(axis=0).astype(np.float64)
        denom = pred_cnt + pos_counts
        f1 = np.divide(2.0 * tp, denom, out=np.zeros_like(denom), where=denom > 0.0)
        improved = f1 > best_f1
        best_f1[improved] = f1[improved]
        best_tau[improved] = float(tau)

    # Apply shrinkage and trust-region clipping toward global_threshold for DAG stability.
    shrunk = (pos_counts * best_tau + shrinkage_strength * global_threshold) / (
        pos_counts + shrinkage_strength
    )
    shrunk = np.where(pos_counts >= min_positives, shrunk, global_threshold)
    lo = max(tau_min, global_threshold - max_delta)
    hi = min(tau_max, global_threshold + max_delta)
    return np.clip(shrunk, lo, hi).astype(np.float32)


def fit_per_depth_thresholds(
    oof_probs: np.ndarray,
    truth_topk: np.ndarray,
    topk_ia_weights: np.ndarray,
    depth_bins: np.ndarray,
    graph: GOGraph,
    topk_graph_indices: np.ndarray,
    *,
    global_threshold: float,
    n_depth_bins: int = 4,
    tau_min: float = 0.05,
    tau_max: float = 0.95,
    grid_step: float = 0.05,
    max_rounds: int = 2,
    temperature: float = 1.0,
    full_gt_weights: np.ndarray | None = None,
) -> np.ndarray:
    """Optimize one threshold per GO depth bin via coordinate ascent on OOF Fmax.

    Args:
        oof_probs: Out-of-fold probabilities of shape ``(N, K)``.
        truth_topk: Propagated boolean ground truth ``(N, K)``.
        topk_ia_weights: IA weights aligned to top-K columns.
        depth_bins: Depth bin index per top-K term, shape ``(K,)``.
        graph: GO DAG for True Path Rule max-propagation.
        topk_graph_indices: Ancestor-closed node indices for top-K columns.
        global_threshold: Initial threshold for all depth bins.
        n_depth_bins: Total number of depth bins ``D``.
        tau_min: Minimum candidate threshold.
        tau_max: Maximum candidate threshold.
        grid_step: Candidate step size for each coordinate sweep.
        max_rounds: Number of full passes over all depth bins.
        temperature: Calibration temperature ``T`` for :func:`calibrate_and_propagate`.
        full_gt_weights: Optional full ground-truth IA weights per protein.

    Returns:
        Float32 array of shape ``(D,)`` containing one threshold per depth bin.
    """
    bins = np.asarray(depth_bins, dtype=np.int64)
    grid = np.arange(tau_min, tau_max + 1e-9, grid_step, dtype=np.float32)
    tau_bins = np.full(n_depth_bins, np.clip(global_threshold, tau_min, tau_max), dtype=np.float32)

    def _score(candidate_bins: np.ndarray) -> float:
        term_tau = candidate_bins[bins][None, :]
        scores = calibrate_and_propagate(
            oof_probs, term_tau, graph, topk_graph_indices, temperature=temperature
        )
        return weighted_fmax(
            scores,
            truth_topk,
            topk_ia_weights,
            gt_weights=full_gt_weights,
        ).fmax

    best_score = _score(tau_bins)
    for _ in range(max_rounds):
        changed = False
        for b in range(n_depth_bins):
            if not np.any(bins == b):
                continue
            current_best_tau = float(tau_bins[b])
            for cand in grid:
                trial = tau_bins.copy()
                trial[b] = float(cand)
                sc = _score(trial)
                if sc > best_score + 1e-9:
                    best_score = sc
                    current_best_tau = float(cand)
                    changed = True
            tau_bins[b] = current_best_tau
        if not changed:
            break
    return tau_bins
