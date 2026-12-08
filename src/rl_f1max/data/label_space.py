"""Top-K prediction vocabulary selection, ancestor closure, and IA coverage."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from rl_f1max.data.annotations import ia_weights
from rl_f1max.data.go_graph import GOGraph


@dataclass(frozen=True)
class NamespaceLabelSpace:
    """Prediction vocabulary and metadata for one GO namespace.

    Attributes:
        namespace: GO namespace name (e.g. ``biological_process``).
        term_ids: Ordered GO term identifiers in the prediction space.
        graph_indices: Node indices in the parent :class:`GOGraph`.
        ia_weights: Information Accretion weight per selected term.
        depths: Longest-path depth from namespace root per selected term.
        depth_bins: Discrete depth bin index per selected term.
        ia_coverage_terms: Fraction of total namespace IA mass covered by selected terms.
        ia_coverage_annotations: Fraction of total ground-truth IA mass across training
            annotations covered by selected terms.
    """

    namespace: str
    term_ids: tuple[str, ...]
    graph_indices: tuple[int, ...]
    ia_weights: tuple[float, ...]
    depths: tuple[int, ...]
    depth_bins: tuple[int, ...]
    ia_coverage_terms: float
    ia_coverage_annotations: float


def select_topk_label_space(
    graph: GOGraph,
    labels_full: sp.csr_matrix,
    ia: Mapping[str, float],
    namespace: str,
    top_k: int,
    *,
    depth_bin_edges: tuple[int, ...] = (2, 4, 6),
    ensure_ancestor_closed: bool = True,
) -> NamespaceLabelSpace:
    """Select the top-K most frequent propagated terms in a namespace.

    Args:
        graph: Ontology graph matching the column order of ``labels_full``.
        labels_full: Propagated binary CSR matrix of shape ``(n_proteins, n_terms)``.
        ia: Mapping from GO term ID to Information Accretion weight.
        namespace: Target GO namespace.
        top_k: Maximum number of top terms to select before optional ancestor closure.
        depth_bin_edges: Inclusive upper bounds for depth binning.
        ensure_ancestor_closed: If True, include all ancestors of the top-K terms so
            that :meth:`GOGraph.propagate_max` can run directly on the subset.

    Returns:
        Constructed :class:`NamespaceLabelSpace` with IA coverage statistics.
    """
    ns_idx = graph.namespace_indices(namespace)
    if ns_idx.size == 0:
        raise ValueError(f"namespace has no terms in graph: {namespace!r}")

    ns_labels = labels_full[:, ns_idx]
    counts = np.asarray(ns_labels.sum(axis=0)).ravel().astype(np.int64)
    present_mask = counts > 0
    present_local = np.flatnonzero(present_mask)
    if present_local.size == 0:
        raise ValueError(f"namespace has no positive training annotations: {namespace!r}")

    # Sort descending by frequency, breaking ties deterministically by node index.
    order = np.lexsort((present_local, -counts[present_local]))
    chosen_local = present_local[order[: min(top_k, present_local.size)]]
    selected = ns_idx[chosen_local]
    if ensure_ancestor_closed:
        selected = graph.close_under_ancestors(selected)
    else:
        selected = np.sort(selected)

    weights_all = ia_weights(graph, ia)
    ns_total_ia = float(weights_all[ns_idx].sum())
    selected_ia = float(weights_all[selected].sum())
    ia_cov_terms = selected_ia / ns_total_ia if ns_total_ia > 0.0 else 0.0

    # Annotation-weighted IA coverage across all training positives in the namespace.
    total_ann_ia = float(counts.astype(np.float64) @ weights_all[ns_idx])
    selected_counts = np.asarray(labels_full[:, selected].sum(axis=0)).ravel().astype(np.float64)
    selected_ann_ia = float(selected_counts @ weights_all[selected])
    ia_cov_ann = selected_ann_ia / total_ann_ia if total_ann_ia > 0.0 else 0.0

    depths = graph.node_depths[selected]
    bins = graph.depth_bins(selected, bin_edges=depth_bin_edges)

    return NamespaceLabelSpace(
        namespace=namespace,
        term_ids=tuple(graph.term_ids[i] for i in selected),
        graph_indices=tuple(int(i) for i in selected),
        ia_weights=tuple(float(weights_all[i]) for i in selected),
        depths=tuple(int(d) for d in depths),
        depth_bins=tuple(int(b) for b in bins),
        ia_coverage_terms=ia_cov_terms,
        ia_coverage_annotations=ia_cov_ann,
    )


def save_label_spaces(
    spaces: Mapping[str, NamespaceLabelSpace],
    path: str | Path,
) -> Path:
    """Serialize namespace label spaces to a JSON file.

    Args:
        spaces: Mapping from namespace name to :class:`NamespaceLabelSpace`.
        path: Output JSON path.

    Returns:
        Path to the saved file.
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {ns: asdict(space) for ns, space in spaces.items()}
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_path


def load_label_spaces(path: str | Path) -> dict[str, NamespaceLabelSpace]:
    """Load namespace label spaces from a JSON file.

    Args:
        path: Path to saved ``label_space.json``.

    Returns:
        Mapping from namespace name to :class:`NamespaceLabelSpace`.
    """
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    spaces: dict[str, NamespaceLabelSpace] = {}
    for ns, item in raw.items():
        spaces[ns] = NamespaceLabelSpace(
            namespace=item["namespace"],
            term_ids=tuple(item["term_ids"]),
            graph_indices=tuple(int(x) for x in item["graph_indices"]),
            ia_weights=tuple(float(x) for x in item["ia_weights"]),
            depths=tuple(int(x) for x in item["depths"]),
            depth_bins=tuple(int(x) for x in item["depth_bins"]),
            ia_coverage_terms=float(item["ia_coverage_terms"]),
            ia_coverage_annotations=float(item["ia_coverage_annotations"]),
        )
    return spaces
