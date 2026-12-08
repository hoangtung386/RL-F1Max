"""Gene Ontology DAG: OBO parsing, ancestor closure, depths, and True Path Rule."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np
import scipy.sparse as sp

DEFAULT_RELATIONS: tuple[str, ...] = ("is_a", "part_of")
_EDGE_CHUNK = 256


@dataclass
class _OboTerm:
    """One ``[Term]`` stanza of an OBO file."""

    term_id: str = ""
    namespace: str = ""
    obsolete: bool = False
    parents: list[str] = field(default_factory=list)


@dataclass(frozen=True, eq=False)
class GOGraph:
    """Directed acyclic graph of GO terms with direct parent edges.

    Attributes:
        term_ids: GO identifiers, one per node, in node order.
        namespaces: GO namespace of each node, e.g. ``biological_process``.
        parents: Sparse CSR matrix where ``parents[c, p] == 1`` if term ``c``
            has direct parent ``p``.
    """

    term_ids: tuple[str, ...]
    namespaces: tuple[str, ...]
    parents: sp.csr_matrix

    def __post_init__(self) -> None:
        """Validate sizes and reject cyclic graphs.

        Raises:
            ValueError: If the arrays disagree in size or the graph has a cycle.
        """
        n = len(self.term_ids)
        if len(self.namespaces) != n or self.parents.shape != (n, n):
            raise ValueError("term_ids, namespaces and parents have inconsistent sizes")
        _node_heights(self.parents)

    @classmethod
    def from_obo(cls, path: str | Path, relations: tuple[str, ...] = DEFAULT_RELATIONS) -> GOGraph:
        """Parse an OBO file into a graph.

        Obsolete terms and terms in the ``external`` namespace are dropped. An
        edge is kept only when parent and child share a namespace, matching the
        CAFA evaluator.

        Args:
            path: Path to an OBO file such as ``go-basic.obo``.
            relations: Relation names read from ``is_a`` and ``relationship`` lines.

        Returns:
            The parsed graph.
        """
        kept = [t for t in _read_obo_terms(path, relations) if _is_kept(t)]
        term_ids = tuple(t.term_id for t in kept)
        namespaces = tuple(t.namespace for t in kept)
        index = {term_id: i for i, term_id in enumerate(term_ids)}

        rows: list[int] = []
        cols: list[int] = []
        for child, term in enumerate(kept):
            for parent_id in term.parents:
                parent = index.get(parent_id)
                if parent is not None and namespaces[parent] == namespaces[child]:
                    rows.append(child)
                    cols.append(parent)

        n = len(term_ids)
        parents = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n, n))
        parents.data[:] = 1.0
        return cls(term_ids=term_ids, namespaces=namespaces, parents=parents)

    @cached_property
    def ancestor_closure(self) -> sp.csr_matrix:
        """Ancestor-or-self relation of the whole graph.

        Returns:
            CSR matrix where ``closure[c, a] == 1`` if ``a`` is ``c`` or an ancestor of ``c``.
        """
        n = len(self.term_ids)
        reach = (self.parents + sp.identity(n, dtype=np.float32, format="csr")).tocsr()
        reach.data[:] = 1.0
        # Repeated squaring doubles the path length; stop when the sparsity pattern is stable.
        while True:
            nxt = (reach @ reach).tocsr()
            nxt.data[:] = 1.0
            if nxt.nnz == reach.nnz:
                return nxt
            reach = nxt

    @cached_property
    def node_depths(self) -> np.ndarray:
        """Longest-path depth of each node from a namespace root.

        Roots (nodes with no parents) have depth 0; every other node's depth is
        one more than the maximum depth of its direct parents.

        Returns:
            Integer array of shape ``(n_terms,)``.
        """
        children = self.parents.T.tocsr()
        n = children.shape[0]
        pending = np.asarray(self.parents.sum(axis=1)).ravel().astype(np.int64)
        depths = np.zeros(n, dtype=np.int64)
        queue: deque[int] = deque(np.flatnonzero(pending == 0).tolist())
        while queue:
            node = queue.popleft()
            for child in children.indices[children.indptr[node] : children.indptr[node + 1]]:
                depths[child] = max(depths[child], depths[node] + 1)
                pending[child] -= 1
                if pending[child] == 0:
                    queue.append(int(child))
        return depths

    def namespace_indices(self, namespace: str) -> np.ndarray:
        """Return node indices belonging to a single GO namespace.

        Args:
            namespace: Namespace name, e.g. ``biological_process``.

        Returns:
            Sorted integer array of node indices in the requested namespace.
        """
        return np.asarray(
            [i for i, ns in enumerate(self.namespaces) if ns == namespace], dtype=np.int64
        )

    def depth_bins(
        self,
        term_indices: np.ndarray,
        bin_edges: tuple[int, ...] = (2, 4, 6),
    ) -> np.ndarray:
        """Assign each term to a discrete depth bin based on longest-path depth.

        With default ``bin_edges=(2, 4, 6)``, bins are:
        - ``0``: depth <= 2 (roots and depths 1-2)
        - ``1``: depth 3-4
        - ``2``: depth 5-6
        - ``3``: depth >= 7

        Args:
            term_indices: Node indices to bin.
            bin_edges: Strictly increasing inclusive upper bounds for bins ``0..D-2``.

        Returns:
            Integer array of bin indices in ``0 .. len(bin_edges)``.
        """
        idx = np.asarray(term_indices, dtype=np.int64)
        depths = self.node_depths[idx]
        edges = np.asarray(bin_edges, dtype=np.int64)
        return np.searchsorted(edges, depths, side="left").astype(np.int64)

    def close_under_ancestors(self, term_indices: np.ndarray) -> np.ndarray:
        """Return the smallest ancestor-closed superset of ``term_indices``.

        Args:
            term_indices: Node indices to close.

        Returns:
            Sorted unique integer array containing all input nodes and their ancestors.
        """
        idx = np.asarray(term_indices, dtype=np.int64)
        if idx.size == 0:
            return np.empty(0, dtype=np.int64)
        ancestors = np.flatnonzero(np.asarray(self.ancestor_closure[idx].sum(axis=0)).ravel() > 0)
        return ancestors.astype(np.int64)

    def index_of(self, term_ids: list[str] | tuple[str, ...]) -> np.ndarray:
        """Return node indices for the given GO identifiers, in the same order.

        Args:
            term_ids: GO identifiers that must exist in the graph.

        Returns:
            Integer array of node indices.

        Raises:
            KeyError: If any identifier is missing.
        """
        lookup = {term_id: i for i, term_id in enumerate(self.term_ids)}
        return np.asarray([lookup[term_id] for term_id in term_ids], dtype=np.int64)

    def propagate_labels(self, labels: sp.spmatrix) -> sp.csr_matrix:
        """Apply the True Path Rule to binary labels.

        Args:
            labels: Sparse matrix of shape (n_proteins, n_terms) with 0/1 entries.

        Returns:
            Boolean CSR matrix in which every ancestor of an annotated term is set.
        """
        propagated = (sp.csr_matrix(labels, dtype=np.float32) @ self.ancestor_closure).tocsr()
        propagated.data = (propagated.data > 0).astype(np.float32)
        propagated.eliminate_zeros()
        return propagated.astype(bool)

    def propagate_max(self, scores: np.ndarray, term_indices: np.ndarray) -> np.ndarray:
        """Max-propagate scores from descendants to ancestors inside a term subset.

        Each term takes the maximum score over itself and all of its descendants.
        This is the True Path Rule applied to real-valued predictions. The subset
        must be closed under ancestors, otherwise a parent relation would pass
        through a node that is missing from the score matrix.

        Args:
            scores: Array of shape (n_proteins, len(term_indices)).
            term_indices: Node indices of the columns of ``scores``.

        Returns:
            Propagated scores with the same shape and dtype as ``scores``.

        Raises:
            ValueError: If shapes disagree or the subset is not ancestor-closed.
        """
        idx = np.asarray(term_indices, dtype=np.int64)
        if scores.ndim != 2 or scores.shape[1] != idx.size:
            raise ValueError("scores must have shape (n_proteins, len(term_indices))")
        self._check_ancestor_closed(idx)

        sub = self.parents[idx][:, idx].tocsr()
        heights = _node_heights(sub)
        child, parent = sub.nonzero()
        order = np.argsort(heights[child], kind="stable")
        child, parent = child[order], parent[order]
        levels = heights[child]

        # Shape (n_terms, n_proteins) so that a row is one term across all proteins.
        values = np.array(scores.T, copy=True, order="C")
        for level in np.unique(levels):
            lo, hi = np.searchsorted(levels, [level, level + 1])
            # Edges within one height level never depend on each other, so chunking them is safe.
            for start in range(lo, hi, _EDGE_CHUNK):
                stop = min(start + _EDGE_CHUNK, hi)
                np.maximum.at(values, parent[start:stop], values[child[start:stop]])
        return np.ascontiguousarray(values.T)

    def _check_ancestor_closed(self, idx: np.ndarray) -> None:
        """Raise if any ancestor of a term in ``idx`` lies outside ``idx``."""
        outside = np.ones(len(self.term_ids), dtype=bool)
        outside[idx] = False
        if self.ancestor_closure[idx][:, np.flatnonzero(outside)].nnz:
            raise ValueError("term subset is not closed under ancestors")


def _read_obo_terms(path: str | Path, relations: tuple[str, ...]) -> list[_OboTerm]:
    """Read every ``[Term]`` stanza from an OBO file."""
    terms: list[_OboTerm] = []
    current: _OboTerm | None = None
    with open(path, encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip()
            if not line or line.startswith("!"):
                continue
            if line.startswith("["):
                current = _OboTerm() if line == "[Term]" else None
                if current is not None:
                    terms.append(current)
                continue
            if current is None or ": " not in line:
                continue

            key, value = line.split(": ", 1)
            if key == "id":
                current.term_id = value
            elif key == "namespace":
                current.namespace = value
            elif key == "is_obsolete":
                current.obsolete = value == "true"
            elif key == "is_a" and "is_a" in relations:
                current.parents.append(value.split()[0])
            elif key == "relationship":
                relation, target = value.split()[:2]
                if relation in relations:
                    current.parents.append(target)
    return terms


def _is_kept(term: _OboTerm) -> bool:
    """Return True for live terms in a real GO namespace."""
    return bool(term.term_id) and not term.obsolete and term.namespace not in ("", "external")


def _node_heights(parents: sp.csr_matrix) -> np.ndarray:
    """Compute the longest path from each node down to a leaf.

    Leaves have height 0. A node's height is one more than the largest height of its children.

    Args:
        parents: Sparse matrix where ``parents[c, p] == 1`` means ``p`` is a parent of ``c``.

    Returns:
        Integer array of heights, one per node.

    Raises:
        ValueError: If the graph contains a cycle.
    """
    n = parents.shape[0]
    pending = np.asarray(parents.sum(axis=0)).ravel().astype(np.int64)  # children per node
    heights = np.zeros(n, dtype=np.int64)
    queue: deque[int] = deque(np.flatnonzero(pending == 0).tolist())
    processed = 0
    while queue:
        node = queue.popleft()
        processed += 1
        for parent in parents.indices[parents.indptr[node] : parents.indptr[node + 1]]:
            heights[parent] = max(heights[parent], heights[node] + 1)
            pending[parent] -= 1
            if pending[parent] == 0:
                queue.append(int(parent))
    if processed != n:
        raise ValueError("GO graph contains a cycle")
    return heights
