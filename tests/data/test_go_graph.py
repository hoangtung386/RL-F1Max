"""Tests for OBO parsing and True Path Rule propagation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

from rl_f1max.data.go_graph import GOGraph


def _edges(graph: GOGraph) -> set[tuple[str, str]]:
    """Return direct (child, parent) edges as GO identifier pairs."""
    rows, cols = graph.parents.nonzero()
    return {(graph.term_ids[r], graph.term_ids[c]) for r, c in zip(rows, cols, strict=True)}


def test_from_obo_keeps_is_a_and_part_of_within_namespace(small_obo: Path) -> None:
    graph = GOGraph.from_obo(small_obo)

    assert graph.term_ids == (
        "GO:0000001",
        "GO:0000002",
        "GO:0000003",
        "GO:0000004",
        "GO:0000005",
        "GO:0000006",
    )
    assert _edges(graph) == {
        ("GO:0000002", "GO:0000001"),  # is_a
        ("GO:0000003", "GO:0000001"),  # is_a
        ("GO:0000003", "GO:0000002"),  # part_of
        ("GO:0000004", "GO:0000002"),  # is_a
        ("GO:0000006", "GO:0000005"),  # is_a in the same namespace
    }


def test_from_obo_drops_obsolete_and_cross_namespace_parents(small_obo: Path) -> None:
    graph = GOGraph.from_obo(small_obo)

    assert "GO:0000007" not in graph.term_ids
    # GO:0000006 -> GO:0000001 crosses namespaces, so it must not appear.
    assert ("GO:0000006", "GO:0000001") not in _edges(graph)


def test_from_obo_rejects_cycles(tmp_path: Path) -> None:
    path = tmp_path / "cycle.obo"
    path.write_text(
        "[Term]\nid: GO:1\nnamespace: x\nis_a: GO:2 ! b\n\n"
        "[Term]\nid: GO:2\nnamespace: x\nis_a: GO:1 ! a\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="cycle"):
        GOGraph.from_obo(path)


def test_ancestor_closure_matches_hand_computed_sets(small_obo: Path) -> None:
    graph = GOGraph.from_obo(small_obo)
    closure = graph.ancestor_closure.toarray()
    # Order: 0=root, 1=b, 2=c, 3=d, 4=cc root, 5=cc child.
    expected_ancestors = {
        0: {0},
        1: {0, 1},
        2: {0, 1, 2},  # c is part_of b and is_a root
        3: {0, 1, 3},  # d -> b -> root
        4: {4},
        5: {4, 5},
    }
    for node, ancestors in expected_ancestors.items():
        assert set(np.flatnonzero(closure[node])) == ancestors


def test_propagate_max_takes_maximum_over_descendants(small_obo: Path) -> None:
    graph = GOGraph.from_obo(small_obo)
    scores = np.array([[0.0, 0.0, 0.4, 0.9, 0.0, 0.2]])  # one protein, all six nodes

    propagated = graph.propagate_max(scores, np.arange(6))

    # root: max(self, b, c, d) = 0.9; b: max(self, d) = 0.9; cc root: max(self, cc child) = 0.2.
    np.testing.assert_allclose(propagated, [[0.9, 0.9, 0.4, 0.9, 0.2, 0.2]])


def test_propagate_max_on_closed_subset(small_obo: Path) -> None:
    graph = GOGraph.from_obo(small_obo)
    # Subset {root, b, d, cc root, cc child} omits c, which no kept term has as an ancestor.
    idx = graph.index_of(["GO:0000001", "GO:0000002", "GO:0000004", "GO:0000005", "GO:0000006"])
    scores = np.array([[0.0, 0.0, 0.9, 0.2, 0.2]])

    propagated = graph.propagate_max(scores, idx)

    np.testing.assert_allclose(propagated, [[0.9, 0.9, 0.9, 0.2, 0.2]])


def test_propagate_max_rejects_subset_that_is_not_ancestor_closed(small_obo: Path) -> None:
    graph = GOGraph.from_obo(small_obo)
    idx = graph.index_of(["GO:0000002", "GO:0000004"])  # b and d, but not their root
    with pytest.raises(ValueError, match="ancestors"):
        graph.propagate_max(np.zeros((1, 2)), idx)


def test_propagate_labels_equals_max_propagation_of_binary_scores(small_obo: Path) -> None:
    graph = GOGraph.from_obo(small_obo)
    rng = np.random.default_rng(42)
    labels = (rng.random((8, 6)) < 0.3).astype(np.float32)

    by_closure = graph.propagate_labels(sp.csr_matrix(labels)).toarray()
    by_scores = graph.propagate_max(labels.astype(np.float64), np.arange(6)) > 0

    np.testing.assert_array_equal(by_closure, by_scores)


def test_node_depths_and_depth_bins_match_longest_path(small_obo: Path) -> None:
    graph = GOGraph.from_obo(small_obo)
    # 0=root(0), 1=b(1), 2=c(is_a root, part_of b -> longest path 2), 3=d(b->root -> 2),
    # 4=cc_root(0), 5=cc_child(1)
    np.testing.assert_array_equal(graph.node_depths, [0, 1, 2, 2, 0, 1])
    bins = graph.depth_bins(np.arange(6), bin_edges=(0, 1, 2))
    np.testing.assert_array_equal(bins, [0, 1, 2, 2, 0, 1])


def test_close_under_ancestors_adds_missing_parents(small_obo: Path) -> None:
    graph = GOGraph.from_obo(small_obo)
    # Selecting only d (index 3) must pull in b (1) and root (0).
    closed = graph.close_under_ancestors(np.array([3]))
    np.testing.assert_array_equal(closed, [0, 1, 3])
