"""IA-weighted Fmax, following the CAFA definition used by ``cafaeval``."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DEFAULT_THRESHOLDS: np.ndarray = np.arange(0.01, 1, 0.01)
"""Threshold grid identical to the one used by ``cafaeval``."""

_BLOCK_ROWS = 4096


@dataclass(frozen=True)
class FmaxResult:
    """Best weighted F-measure over a threshold grid.

    Attributes:
        fmax: Maximum weighted F1 over thresholds.
        threshold: Threshold that reaches ``fmax`` (first one on ties).
        precision: Weighted precision at ``threshold``.
        recall: Weighted recall at ``threshold``.
        coverage: Fraction of proteins with at least one prediction at ``threshold``.
    """

    fmax: float
    threshold: float
    precision: float
    recall: float
    coverage: float


def weighted_pr_curve(
    scores: np.ndarray,
    truth: np.ndarray,
    weights: np.ndarray,
    thresholds: np.ndarray = DEFAULT_THRESHOLDS,
    *,
    gt_weights: np.ndarray | None = None,
) -> np.ndarray:
    """Compute weighted precision, recall and coverage for each threshold.

    Precision is averaged over proteins with at least one predicted term of
    positive weight. Recall is averaged over all proteins, including those whose
    true-label weight is 0 (they contribute 0). This matches ``cafaeval``.

    When ``scores`` and ``truth`` cover only a top-K prediction vocabulary while
    evaluation must span all propagated ground-truth terms, pass the precomputed
    full ground-truth IA weight per protein via ``gt_weights``. Because terms
    outside top-K have score 0 and never cross any positive threshold, this gives
    the exact same result as padding ``scores`` to the full ontology.

    Args:
        scores: Propagated prediction scores, shape (n_proteins, n_terms).
        truth: Propagated boolean labels, shape (n_proteins, n_terms).
        weights: Non-negative IA weight per term, shape (n_terms,).
        thresholds: Thresholds in ascending order.
        gt_weights: Optional precomputed total ground-truth IA weight per protein,
            shape ``(n_proteins,)``.

    Returns:
        Float array of shape (len(thresholds), 3) with columns precision, recall, coverage.

    Raises:
        ValueError: If shapes are inconsistent, weights are negative, or there are no proteins.
    """
    scores = np.asarray(scores)
    truth = np.asarray(truth, dtype=bool)
    weights = np.asarray(weights, dtype=np.float64)
    thresholds = np.asarray(thresholds, dtype=np.float64)
    _validate(scores, truth, weights, gt_weights=gt_weights)

    gt_weights_arr = np.asarray(gt_weights, dtype=np.float64) if gt_weights is not None else None

    n_proteins = scores.shape[0]
    precision_sum = np.zeros(len(thresholds))
    recall_sum = np.zeros(len(thresholds))
    n_predicted = np.zeros(len(thresholds))

    # Proteins are processed in blocks to keep the dense temporaries small.
    for start in range(0, n_proteins, _BLOCK_ROWS):
        stop = start + _BLOCK_ROWS
        block_scores = scores[start:stop]
        block_truth = truth[start:stop]
        gt_weight = (
            gt_weights_arr[start:stop]
            if gt_weights_arr is not None
            else block_truth.astype(np.float64) @ weights
        )
        has_gt = gt_weight > 0

        for i, threshold in enumerate(thresholds):
            predicted = block_scores >= threshold
            pred_weight = predicted.astype(np.float64) @ weights
            tp_weight = (predicted & block_truth).astype(np.float64) @ weights

            has_pred = pred_weight > 0
            precision_sum[i] += np.divide(
                tp_weight, pred_weight, out=np.zeros_like(tp_weight), where=has_pred
            ).sum()
            recall_sum[i] += np.divide(
                tp_weight, gt_weight, out=np.zeros_like(tp_weight), where=has_gt
            ).sum()
            n_predicted[i] += has_pred.sum()

    precision = np.divide(
        precision_sum, n_predicted, out=np.zeros_like(precision_sum), where=n_predicted > 0
    )
    recall = recall_sum / n_proteins
    coverage = n_predicted / n_proteins
    return np.column_stack([precision, recall, coverage])


def weighted_fmax(
    scores: np.ndarray,
    truth: np.ndarray,
    weights: np.ndarray,
    thresholds: np.ndarray = DEFAULT_THRESHOLDS,
    *,
    gt_weights: np.ndarray | None = None,
) -> FmaxResult:
    """Compute the IA-weighted Fmax over a threshold grid.

    Args:
        scores: Propagated prediction scores, shape (n_proteins, n_terms).
        truth: Propagated boolean labels, shape (n_proteins, n_terms).
        weights: Non-negative IA weight per term, shape (n_terms,).
        thresholds: Thresholds in ascending order.
        gt_weights: Optional precomputed full ground-truth IA weight per protein.

    Returns:
        The best F1 and the metrics at that threshold.
    """
    curve = weighted_pr_curve(scores, truth, weights, thresholds, gt_weights=gt_weights)
    precision, recall = curve[:, 0], curve[:, 1]
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(denom), where=denom > 0)

    best = int(np.argmax(f1))
    return FmaxResult(
        fmax=float(f1[best]),
        threshold=float(np.asarray(thresholds, dtype=np.float64)[best]),
        precision=float(precision[best]),
        recall=float(recall[best]),
        coverage=float(curve[best, 2]),
    )


def _validate(
    scores: np.ndarray,
    truth: np.ndarray,
    weights: np.ndarray,
    *,
    gt_weights: np.ndarray | None = None,
) -> None:
    """Check that inputs describe the same protein-by-term matrix."""
    if scores.ndim != 2 or scores.shape != truth.shape:
        raise ValueError("scores and truth must be 2-D arrays of the same shape")
    if weights.shape != (scores.shape[1],):
        raise ValueError("weights must have one entry per term")
    if scores.shape[0] == 0:
        raise ValueError("at least one protein is required")
    if np.any(weights < 0) or not np.all(np.isfinite(weights)):
        raise ValueError("weights must be finite and non-negative")
    if gt_weights is not None:
        gt_arr = np.asarray(gt_weights, dtype=np.float64)
        if gt_arr.shape != (scores.shape[0],):
            raise ValueError("gt_weights must have shape (n_proteins,)")
        if np.any(gt_arr < 0) or not np.all(np.isfinite(gt_arr)):
            raise ValueError("gt_weights must be finite and non-negative")
