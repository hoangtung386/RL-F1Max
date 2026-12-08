"""Tests for annotation and IA loading."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from rl_f1max.data.annotations import (
    build_label_matrix,
    ia_weights,
    read_annotations,
    read_ia,
)
from rl_f1max.data.go_graph import GOGraph


def test_read_ia_parses_two_column_file(tmp_path: Path) -> None:
    path = tmp_path / "ia.tsv"
    path.write_text("GO:0000001\t0.0\nGO:0000002\t2.5\n", encoding="utf-8")

    assert read_ia(path) == {"GO:0000001": 0.0, "GO:0000002": 2.5}


def test_ia_weights_defaults_missing_and_non_finite_to_zero(small_obo: Path) -> None:
    graph = GOGraph.from_obo(small_obo)
    ia = {"GO:0000002": 2.0, "GO:0000003": float("inf"), "GO:0000004": float("nan")}

    weights = ia_weights(graph, ia)

    np.testing.assert_array_equal(weights, [0.0, 2.0, 0.0, 0.0, 0.0, 0.0])


def test_read_annotations_rejects_missing_columns(tmp_path: Path) -> None:
    path = tmp_path / "terms.tsv"
    path.write_text("EntryID\tterm\nP1\tGO:0000004\n", encoding="utf-8")

    with pytest.raises(ValueError, match="aspect"):
        read_annotations(path)


def test_build_label_matrix_propagates_and_drops_unknown_terms(
    small_obo: Path, tmp_path: Path
) -> None:
    graph = GOGraph.from_obo(small_obo)
    path = tmp_path / "terms.tsv"
    path.write_text(
        "EntryID\tterm\taspect\n"
        "P1\tGO:0000004\tP\n"  # d -> b -> root
        "P2\tGO:0000003\tP\n"  # c -> b, root
        "P2\tGO:9999999\tP\n"  # unknown term, dropped
        "P3\tGO:0000006\tC\n",  # cc child -> cc root
        encoding="utf-8",
    )

    labels, proteins = build_label_matrix(read_annotations(path), graph)

    assert proteins == ("P1", "P2", "P3")
    expected = np.array(
        [
            [1, 1, 0, 1, 0, 0],  # P1: root, b, d
            [1, 1, 1, 0, 0, 0],  # P2: root, b, c
            [0, 0, 0, 0, 1, 1],  # P3: cc root, cc child
        ],
        dtype=bool,
    )
    np.testing.assert_array_equal(labels.toarray(), expected)
