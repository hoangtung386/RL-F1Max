"""Multi-namespace evaluation and fold/seed metric aggregation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from rl_f1max.evaluation.fmax import DEFAULT_THRESHOLDS, FmaxResult, weighted_fmax


@dataclass(frozen=True)
class MultiNamespaceReport:
    """IA-weighted Fmax summary across GO namespaces plus macro average.

    Attributes:
        per_namespace: Mapping from namespace name to :class:`FmaxResult`.
        mean_fmax: Unweighted mean of ``fmax`` across evaluated namespaces.
        mean_coverage: Unweighted mean of ``coverage`` across evaluated namespaces.
    """

    per_namespace: dict[str, FmaxResult]
    mean_fmax: float
    mean_coverage: float


def evaluate_all_namespaces(
    namespace_inputs: Mapping[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]],
    *,
    thresholds: np.ndarray = DEFAULT_THRESHOLDS,
) -> MultiNamespaceReport:
    """Evaluate propagated scores on every GO namespace and compute their mean.

    Args:
        namespace_inputs: Mapping from namespace to
            ``(scores, truth_topk, topk_weights, full_gt_weights)``.
        thresholds: Threshold grid for :func:`weighted_fmax`.

    Returns:
        :class:`MultiNamespaceReport` with per-namespace and mean scores.
    """
    results: dict[str, FmaxResult] = {}
    for ns, (scores, truth, weights, gt_w) in namespace_inputs.items():
        results[ns] = weighted_fmax(scores, truth, weights, thresholds=thresholds, gt_weights=gt_w)
    mean_fmax = float(np.mean([r.fmax for r in results.values()])) if results else 0.0
    mean_cov = float(np.mean([r.coverage for r in results.values()])) if results else 0.0
    return MultiNamespaceReport(
        per_namespace=results,
        mean_fmax=mean_fmax,
        mean_coverage=mean_cov,
    )


METRICS_COLUMNS: tuple[str, ...] = (
    "base_model",
    "method",
    "namespace",
    "seed",
    "outer_fold",
    "fmax",
    "coverage",
    "best_epoch",
)


def to_metrics_frame(records: list[dict[str, object]], *, base_model: str) -> pd.DataFrame:
    """Build a ``metrics.csv`` DataFrame with the unified schema ``METRICS_COLUMNS``.

    Args:
        records: One dict per ``(method, seed, outer_fold)`` with keys ``method``,
            ``namespace``, ``seed``, ``outer_fold``, ``fmax``, ``coverage`` and optionally
            ``best_epoch`` (left empty when not applicable).
        base_model: Name of the base model whose probabilities produced the records.

    Returns:
        DataFrame whose columns are exactly ``METRICS_COLUMNS`` in order.
    """
    frame = pd.DataFrame(records)
    if frame.empty:
        return pd.DataFrame(columns=list(METRICS_COLUMNS))
    frame["base_model"] = base_model
    if "best_epoch" not in frame.columns:
        frame["best_epoch"] = np.nan
    return frame.loc[:, list(METRICS_COLUMNS)]


def aggregate_fold_seed_metrics(records: pd.DataFrame) -> pd.DataFrame:
    """Compute ``mean`` and ``std`` across folds/seeds per base model, method, and namespace.

    Args:
        records: Long-format DataFrame with columns ``base_model``, ``method``,
            ``namespace``, ``fmax``, and ``coverage``.

    Returns:
        Aggregated DataFrame with ``fmax_mean``, ``fmax_std``, ``coverage_mean``,
        ``coverage_std``, and ``n_runs``.
    """
    required = {"base_model", "method", "namespace", "fmax", "coverage"}
    missing = required - set(records.columns)
    if missing:
        raise ValueError(f"records DataFrame missing columns: {sorted(missing)}")

    grouped = (
        records.groupby(["base_model", "method", "namespace"], as_index=False, sort=False)
        .agg(
            fmax_mean=("fmax", "mean"),
            fmax_std=("fmax", "std"),
            coverage_mean=("coverage", "mean"),
            coverage_std=("coverage", "std"),
            n_runs=("fmax", "count"),
        )
        .fillna({"fmax_std": 0.0, "coverage_std": 0.0})
    )
    return grouped
