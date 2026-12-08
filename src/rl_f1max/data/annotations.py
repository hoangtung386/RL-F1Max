"""Read CAFA annotation and IA files and build propagated label matrices."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from rl_f1max.data.go_graph import GOGraph


def read_annotations(path: str | Path) -> pd.DataFrame:
    """Read a CAFA ``train_terms.tsv`` file.

    Args:
        path: Path to a tab-separated file with columns EntryID, term, aspect.

    Returns:
        DataFrame with one row per (protein, term) annotation, as stored in the file.
        Labels are not propagated.
    """
    frame = pd.read_csv(path, sep="\t", dtype=str)
    missing = {"EntryID", "term", "aspect"} - set(frame.columns)
    if missing:
        raise ValueError(f"annotation file is missing columns: {sorted(missing)}")
    return frame


def read_ia(path: str | Path) -> dict[str, float]:
    """Read Information Accretion weights from a two-column TSV file.

    Args:
        path: Path to a file with lines ``GO:xxxxxxx<TAB>weight``.

    Returns:
        Mapping from GO identifier to IA weight.
    """
    frame = pd.read_csv(path, sep="\t", header=None, names=["term", "ia"], dtype={"term": str})
    return dict(zip(frame["term"], frame["ia"].astype(float), strict=True))


def ia_weights(graph: GOGraph, ia: Mapping[str, float]) -> np.ndarray:
    """Align IA weights with the node order of a graph.

    Terms without a weight get 0. Non-finite values are replaced by 0, as the
    CAFA evaluator does.

    Args:
        graph: Ontology whose node order defines the output.
        ia: Mapping from GO identifier to IA weight.

    Returns:
        Float array of shape (n_terms,).
    """
    weights = np.array([ia.get(term_id, 0.0) for term_id in graph.term_ids], dtype=np.float64)
    return np.nan_to_num(weights, nan=0.0, posinf=0.0, neginf=0.0)


def build_label_matrix(
    annotations: pd.DataFrame, graph: GOGraph
) -> tuple[sp.csr_matrix, tuple[str, ...]]:
    """Build a propagated binary label matrix.

    Annotations whose term is not in the graph are dropped.

    Args:
        annotations: Output of :func:`read_annotations`.
        graph: Ontology used for propagation and for the column order.

    Returns:
        A tuple of the boolean CSR matrix (n_proteins, n_terms) and the protein
        identifiers that give its row order.
    """
    term_index = {term_id: i for i, term_id in enumerate(graph.term_ids)}
    known = annotations[annotations["term"].isin(term_index)]

    proteins = tuple(sorted(known["EntryID"].unique()))
    protein_index = {pid: i for i, pid in enumerate(proteins)}
    rows = known["EntryID"].map(protein_index).to_numpy(dtype=np.int64)
    cols = known["term"].map(term_index).to_numpy(dtype=np.int64)

    labels = sp.csr_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, cols)),
        shape=(len(proteins), len(graph.term_ids)),
    )
    labels.data[:] = 1.0
    return graph.propagate_labels(labels), proteins
