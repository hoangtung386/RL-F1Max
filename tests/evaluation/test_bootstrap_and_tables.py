"""Tests for paired bootstrap CI, multi-namespace metrics, and paper table exporters."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rl_f1max.evaluation.bootstrap import paired_bootstrap_fmax
from rl_f1max.evaluation.metrics import aggregate_fold_seed_metrics, evaluate_all_namespaces
from rl_f1max.evaluation.tables import (
    build_bootstrap_table,
    build_main_results_table,
    export_table,
)


def test_paired_bootstrap_detects_clear_improvement() -> None:
    rng = np.random.default_rng(0)
    truth = rng.random((40, 5)) < 0.4
    weights = np.array([1.0, 2.0, 1.5, 3.0, 2.5])

    scores_good = np.where(truth, 0.85, 0.15)
    scores_weak = rng.random((40, 5))

    res = paired_bootstrap_fmax(scores_good, scores_weak, truth, weights, n_resamples=200, seed=42)
    assert res.delta_observed > 0.0
    assert res.ci_low > 0.0
    assert res.ci_low <= res.delta_mean <= res.ci_high


def test_multi_namespace_and_table_export(tmp_path: Path) -> None:
    truth = np.array([[True, False], [False, True]])
    scores = np.array([[0.9, 0.1], [0.2, 0.8]])
    weights = np.array([1.0, 2.0])

    report = evaluate_all_namespaces(
        {
            "biological_process": (scores, truth, weights, None),
            "molecular_function": (scores, truth, weights, None),
        }
    )
    assert report.mean_fmax == pytest.approx(1.0)

    records = pd.DataFrame(
        [
            {
                "base_model": "mlp_bce",
                "method": "rl_depth",
                "namespace": "BPO",
                "fmax": 0.52,
                "coverage": 0.98,
            },
            {
                "base_model": "mlp_bce",
                "method": "rl_depth",
                "namespace": "BPO",
                "fmax": 0.54,
                "coverage": 0.99,
            },
            {
                "base_model": "mlp_bce",
                "method": "global_tau",
                "namespace": "BPO",
                "fmax": 0.50,
                "coverage": 0.97,
            },
        ]
    )
    agg = aggregate_fold_seed_metrics(records)
    table1 = build_main_results_table(agg)
    files = export_table(table1, tmp_path / "table1")
    assert all(p.exists() for p in files.values())

    boot = paired_bootstrap_fmax(scores, scores, truth, weights, n_resamples=20, seed=0)
    table3 = build_bootstrap_table({"A vs B": boot})
    assert len(table3) == 1
