"""Fast paired protein-level bootstrap confidence intervals for ΔFmax."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rl_f1max.evaluation.fmax import DEFAULT_THRESHOLDS


@dataclass(frozen=True)
class BootstrapResult:
    """Paired bootstrap comparison of method A minus method B.

    Attributes:
        fmax_a: Observed Fmax of method A on the full pooled OOF predictions.
        fmax_b: Observed Fmax of method B on the full pooled OOF predictions.
        delta_observed: Observed difference ``fmax_a - fmax_b``.
        delta_mean: Mean bootstrap difference across resamples.
        ci_low: Lower bound of the two-sided confidence interval.
        ci_high: Upper bound of the two-sided confidence interval.
        p_value: Two-sided empirical bootstrap p-value testing ``delta == 0``.
        n_resamples: Number of bootstrap iterations.
    """

    fmax_a: float
    fmax_b: float
    delta_observed: float
    delta_mean: float
    ci_low: float
    ci_high: float
    p_value: float
    n_resamples: int


def _per_protein_pr_matrices(
    scores: np.ndarray,
    truth: np.ndarray,
    weights: np.ndarray,
    thresholds: np.ndarray,
    gt_weights: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute per-protein precision, recall, and prediction flags per threshold."""
    n_proteins = scores.shape[0]
    n_thr = len(thresholds)
    w = np.asarray(weights, dtype=np.float64)
    y = np.asarray(truth, dtype=bool)
    gt_w = (
        np.asarray(gt_weights, dtype=np.float64)
        if gt_weights is not None
        else y.astype(np.float64) @ w
    )
    has_gt = gt_w > 0.0

    prec_mat = np.zeros((n_proteins, n_thr), dtype=np.float64)
    rec_mat = np.zeros((n_proteins, n_thr), dtype=np.float64)
    pred_mat = np.zeros((n_proteins, n_thr), dtype=np.float64)

    for j, thr in enumerate(thresholds):
        pred = scores >= thr
        pred_w = pred.astype(np.float64) @ w
        tp_w = (pred & y).astype(np.float64) @ w
        has_pred = pred_w > 0.0

        prec_mat[:, j] = np.divide(tp_w, pred_w, out=np.zeros(n_proteins), where=has_pred)
        rec_mat[:, j] = np.divide(tp_w, gt_w, out=np.zeros(n_proteins), where=has_gt)
        pred_mat[:, j] = has_pred.astype(np.float64)

    return prec_mat, rec_mat, pred_mat


def _fmax_from_weights(
    protein_counts: np.ndarray,
    prec_mat: np.ndarray,
    rec_mat: np.ndarray,
    pred_mat: np.ndarray,
    n_proteins: int,
) -> float:
    """Compute weighted Fmax for a bootstrap sample represented by protein multiplicities."""
    w = protein_counts.astype(np.float64)
    n_pred = w @ pred_mat
    prec = np.divide(w @ prec_mat, n_pred, out=np.zeros_like(n_pred), where=n_pred > 0.0)
    rec = (w @ rec_mat) / float(n_proteins)
    denom = prec + rec
    f1 = np.divide(2.0 * prec * rec, denom, out=np.zeros_like(denom), where=denom > 0.0)
    return float(np.max(f1))


def paired_bootstrap_fmax(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    truth: np.ndarray,
    weights: np.ndarray,
    *,
    gt_weights: np.ndarray | None = None,
    thresholds: np.ndarray = DEFAULT_THRESHOLDS,
    n_resamples: int = 1000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> BootstrapResult:
    """Compute paired protein-level bootstrap CI for ``Fmax(A) - Fmax(B)``.

    Args:
        scores_a: Propagated scores of method A, shape ``(n_proteins, n_terms)``.
        scores_b: Propagated scores of method B, shape ``(n_proteins, n_terms)``.
        truth: Propagated boolean ground truth, shape ``(n_proteins, n_terms)``.
        weights: Non-negative IA weights, shape ``(n_terms,)``.
        gt_weights: Optional precomputed full ground-truth IA weight per protein.
        thresholds: Threshold grid for Fmax evaluation.
        n_resamples: Number of paired protein resamples (default 1000).
        confidence_level: Two-sided confidence level (default 0.95).
        seed: Random seed for reproducible resampling.

    Returns:
        :class:`BootstrapResult` summarizing observed and bootstrapped differences.
    """
    if scores_a.shape != scores_b.shape or scores_a.shape != truth.shape:
        raise ValueError("scores_a, scores_b, and truth must have identical shapes")
    if n_resamples < 1:
        raise ValueError("n_resamples must be positive")

    n_proteins = scores_a.shape[0]
    pa, ra, ha = _per_protein_pr_matrices(scores_a, truth, weights, thresholds, gt_weights)
    pb, rb, hb = _per_protein_pr_matrices(scores_b, truth, weights, thresholds, gt_weights)

    ones = np.ones(n_proteins, dtype=np.int64)
    obs_a = _fmax_from_weights(ones, pa, ra, ha, n_proteins)
    obs_b = _fmax_from_weights(ones, pb, rb, hb, n_proteins)
    obs_delta = obs_a - obs_b

    rng = np.random.default_rng(seed)
    deltas = np.empty(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        idx = rng.integers(0, n_proteins, size=n_proteins)
        counts = np.bincount(idx, minlength=n_proteins)
        fa = _fmax_from_weights(counts, pa, ra, ha, n_proteins)
        fb = _fmax_from_weights(counts, pb, rb, hb, n_proteins)
        deltas[i] = fa - fb

    alpha = 1.0 - confidence_level
    ci_low, ci_high = np.quantile(deltas, [alpha / 2.0, 1.0 - alpha / 2.0])
    p_le = float(np.mean(deltas <= 0.0))
    p_ge = float(np.mean(deltas >= 0.0))
    p_value = min(1.0, 2.0 * min(p_le, p_ge))

    return BootstrapResult(
        fmax_a=obs_a,
        fmax_b=obs_b,
        delta_observed=obs_delta,
        delta_mean=float(np.mean(deltas)),
        ci_low=float(ci_low),
        ci_high=float(ci_high),
        p_value=p_value,
        n_resamples=n_resamples,
    )
