"""Tests for IA-weighted Fmax, including agreement with the official cafaeval."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from rl_f1max.data.annotations import build_label_matrix, ia_weights, read_annotations
from rl_f1max.data.go_graph import GOGraph
from rl_f1max.evaluation.fmax import DEFAULT_THRESHOLDS, weighted_fmax, weighted_pr_curve


def test_single_threshold_matches_hand_computation() -> None:
    # Two proteins, two terms with IA weights 1 and 3.
    # p1 predicts term 0 only (truth: term 0). p2 predicts both (truth: term 1).
    # Threshold 0.5:
    #   p1: pred weight 1, tp 1 -> precision 1
    #   p2: pred weight 1 + 3 = 4, tp 3 -> precision 0.75
    #   precision = (1 + 0.75) / 2 = 0.875; recall = (1/1 + 3/3) / 2 = 1.
    #   F = 2 * 0.875 * 1 / (0.875 + 1) = 14 / 15.
    scores = np.array([[0.9, 0.2], [0.6, 0.7]])
    truth = np.array([[True, False], [False, True]])
    weights = np.array([1.0, 3.0])

    result = weighted_fmax(scores, truth, weights, thresholds=np.array([0.5]))

    assert result.precision == pytest.approx(0.875)
    assert result.recall == pytest.approx(1.0)
    assert result.coverage == pytest.approx(1.0)
    assert result.fmax == pytest.approx(14 / 15)


def _reference_fmax(
    scores: np.ndarray, truth: np.ndarray, weights: np.ndarray, thresholds: np.ndarray
) -> float:
    """Slow, obviously-correct loop implementation used only to check the fast version."""
    n_proteins = scores.shape[0]
    best = 0.0
    for t in thresholds:
        precisions: list[float] = []
        recall_total = 0.0
        for i in range(n_proteins):
            pred = [k for k in range(scores.shape[1]) if scores[i, k] >= t]
            gt = [k for k in range(scores.shape[1]) if truth[i, k]]
            pred_w = sum(weights[k] for k in pred)
            gt_w = sum(weights[k] for k in gt)
            tp_w = sum(weights[k] for k in pred if truth[i, k])
            if pred_w > 0:
                precisions.append(tp_w / pred_w)
            if gt_w > 0:
                recall_total += tp_w / gt_w
        if not precisions:
            continue
        precision = sum(precisions) / len(precisions)
        recall = recall_total / n_proteins
        if precision + recall > 0:
            best = max(best, 2 * precision * recall / (precision + recall))
    return best


def test_matches_brute_force_reference_on_random_data() -> None:
    rng = np.random.default_rng(42)
    scores = np.round(rng.random((12, 7)), 2)
    truth = rng.random((12, 7)) < 0.35
    weights = rng.random(7) * 5
    weights[2] = 0.0  # a zero-IA term must not contribute

    fast = weighted_fmax(scores, truth, weights, DEFAULT_THRESHOLDS).fmax
    slow = _reference_fmax(scores, truth, weights, DEFAULT_THRESHOLDS)

    assert fast == pytest.approx(slow, abs=1e-12)


def test_pr_curve_is_shaped_per_threshold() -> None:
    curve = weighted_pr_curve(np.ones((3, 2)), np.ones((3, 2), dtype=bool), np.ones(2))

    assert curve.shape == (len(DEFAULT_THRESHOLDS), 3)


@dataclass
class _CafaFixture:
    """Paths written for cafaeval and the arrays our implementation should receive."""

    obo: Path
    gt: Path
    ia: Path
    pred_dir: Path
    # Per namespace: (propagated scores, propagated truth, IA weights).
    per_namespace: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]


def _write_cafa_inputs(tmp_path: Path, seed: int) -> _CafaFixture:
    """Write a random two-namespace ontology, annotations, IA and predictions."""
    rng = np.random.default_rng(seed)
    aspects = {"biological_process": "P", "molecular_function": "F"}
    ns_terms: dict[str, list[str]] = {ns: [] for ns in aspects}
    term_ids: list[str] = []

    # Random DAG: each term may point to up to two earlier terms in its namespace.
    obo_lines: list[str] = []
    for counter, ns in enumerate([ns for ns in aspects for _ in range(7)], start=1):
        term_id = f"GO:{counter:07d}"
        parents = [p for p in ns_terms[ns] if rng.random() < 0.4][:2]
        obo_lines += ["[Term]", f"id: {term_id}", f"name: t{counter}", f"namespace: {ns}"]
        obo_lines += [f"is_a: {p} ! parent" for p in parents]
        obo_lines.append("")
        ns_terms[ns].append(term_id)
        term_ids.append(term_id)
    obo = tmp_path / "onto.obo"
    obo.write_text("\n".join(obo_lines), encoding="utf-8")
    ns_of = {t: ns for ns, terms in ns_terms.items() for t in terms}

    # Ground-truth annotations on the raw (unpropagated) terms.
    proteins = [f"P{i:05d}" for i in range(10)]
    gt_rows: list[tuple[str, str]] = [
        (pid, t) for pid in proteins for t in term_ids if rng.random() < 0.3
    ]
    gt = tmp_path / "gt.tsv"  # cafaeval format: headerless "protein<TAB>term"
    gt.write_text("".join(f"{p}\t{t}\n" for p, t in gt_rows), encoding="utf-8")
    terms_file = tmp_path / "train_terms.tsv"  # our format: header plus aspect column
    terms_file.write_text(
        "EntryID\tterm\taspect\n" + "".join(f"{p}\t{t}\t{aspects[ns_of[t]]}\n" for p, t in gt_rows),
        encoding="utf-8",
    )

    ia_values = {t: float(rng.random() * 4) for t in term_ids}
    ia_values[term_ids[3]] = 0.0
    ia = tmp_path / "ia.tsv"
    ia.write_text("".join(f"{t}\t{v}\n" for t, v in ia_values.items()), encoding="utf-8")

    # Sparse raw predictions for every protein; cafaeval and we propagate them ourselves.
    raw: dict[tuple[str, str], float] = {}
    pred_lines: list[str] = []
    for pid in proteins:
        for t in term_ids:
            if rng.random() < 0.5:
                text = f"{rng.random():.2f}"
                raw[(pid, t)] = float(text)
                pred_lines.append(f"{pid}\t{t}\t{text}\n")
    pred_dir = tmp_path / "pred"
    pred_dir.mkdir()
    (pred_dir / "model.tsv").write_text("".join(pred_lines), encoding="utf-8")

    graph = GOGraph.from_obo(obo)
    labels, label_proteins = build_label_matrix(read_annotations(terms_file), graph)
    truth_all = labels.toarray()
    weights_all = ia_weights(graph, ia_values)
    row_of = {p: i for i, p in enumerate(label_proteins)}

    per_namespace: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for ns, terms in ns_terms.items():
        idx = graph.index_of(terms)
        # cafaeval evaluates only proteins that have ground truth in this namespace.
        ns_proteins = sorted({p for p, t in gt_rows if ns_of[t] == ns})
        raw_scores = np.array(
            [[raw.get((p, t), 0.0) for t in terms] for p in ns_proteins], dtype=np.float64
        )
        scores = graph.propagate_max(raw_scores, idx)
        truth = truth_all[[row_of[p] for p in ns_proteins]][:, idx]
        per_namespace[ns] = (scores, truth, weights_all[idx])

    return _CafaFixture(obo, gt, ia, pred_dir, per_namespace)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_matches_official_cafaeval(tmp_path: Path, seed: int) -> None:
    cafaeval = pytest.importorskip("cafaeval.evaluation")
    fixture = _write_cafa_inputs(tmp_path, seed)

    _, best = cafaeval.cafa_eval(
        str(fixture.obo),
        str(fixture.pred_dir),
        str(fixture.gt),
        ia=str(fixture.ia),
        prop="max",
        norm="cafa",
        n_cpu=1,
    )
    reference = best["f_w"].reset_index()
    official = dict(zip(reference["ns"], reference["f_w"], strict=True))

    assert set(official) == set(fixture.per_namespace)
    for ns, (scores, truth, weights) in fixture.per_namespace.items():
        ours = weighted_fmax(scores, truth, weights).fmax
        assert ours == pytest.approx(official[ns], abs=1e-6), ns


def test_weighted_fmax_with_full_gt_weights_matches_full_zero_padded() -> None:
    rng = np.random.default_rng(7)
    full_truth = rng.random((10, 6)) < 0.4
    full_weights = np.array([0.0, 1.5, 2.0, 3.0, 0.5, 4.0])
    topk_cols = np.array([0, 1, 2, 3])

    topk_scores = np.round(rng.random((10, 4)), 2)
    full_scores = np.zeros((10, 6), dtype=np.float64)
    full_scores[:, topk_cols] = topk_scores

    full_gt_w = full_truth.astype(np.float64) @ full_weights
    fast = weighted_fmax(
        topk_scores, full_truth[:, topk_cols], full_weights[topk_cols], gt_weights=full_gt_w
    )
    exact = weighted_fmax(full_scores, full_truth, full_weights)

    assert fast.fmax == pytest.approx(exact.fmax, abs=1e-12)
    assert fast.recall == pytest.approx(exact.recall, abs=1e-12)
    assert fast.coverage == pytest.approx(exact.coverage, abs=1e-12)
