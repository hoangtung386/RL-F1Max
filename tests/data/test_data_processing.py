"""Tests for FASTA, embeddings, cluster splitting, label space, and sparse Dataset."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import scipy.sparse as sp

from rl_f1max.data.annotations import build_label_matrix, read_annotations
from rl_f1max.data.dataset import ProteinEmbeddingDataset
from rl_f1max.data.embeddings import load_embeddings
from rl_f1max.data.fasta import parse_protein_id, read_fasta_lengths, read_taxonomy
from rl_f1max.data.go_graph import GOGraph
from rl_f1max.data.label_space import (
    load_label_spaces,
    save_label_spaces,
    select_topk_label_space,
)
from rl_f1max.data.splitting import build_nested_splits, load_splits, save_splits


def test_fasta_and_taxonomy_parsing(tmp_path: Path) -> None:
    assert parse_protein_id(">sp|P12345|PROT_HUMAN desc") == "P12345"
    assert parse_protein_id(">Q99999 desc") == "Q99999"

    fasta = tmp_path / "seqs.fasta"
    fasta.write_text(">sp|P1|A\nACDE\nFG\n>P2\nMKL\n", encoding="utf-8")
    assert read_fasta_lengths(fasta) == {"P1": 6, "P2": 3}

    tax = tmp_path / "tax.tsv"
    tax.write_text("EntryID\ttaxon\nP1\t9606\nP2\t10090\n", encoding="utf-8")
    assert read_taxonomy(tax) == {"P1": "9606", "P2": "10090"}


def test_embeddings_alignment(tmp_path: Path) -> None:
    mat = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32)
    emb_path = tmp_path / "emb.npy"
    ids_path = tmp_path / "ids.txt"
    np.save(emb_path, mat)
    ids_path.write_text("P2\nP1\nP3\n", encoding="utf-8")

    store = load_embeddings(emb_path, ids_path, mmap=True)
    aligned = store.align_to(["P3", "P1"])
    np.testing.assert_allclose(aligned, [[5.0, 6.0], [3.0, 4.0]])


def test_nested_splits_keep_clusters_together(tmp_path: Path) -> None:
    proteins = [f"P{i}" for i in range(12)]
    # 6 clusters of 2 proteins each
    cluster_map = {f"P{i}": f"C{i // 2}" for i in range(12)}
    splits = build_nested_splits(proteins, cluster_map, n_outer_folds=3, n_inner_folds=2)

    # No cluster may span multiple outer folds.
    for _, grp in splits.groupby("cluster_id"):
        assert grp["outer_fold"].nunique() == 1

    # Inside every outer fold, no cluster may span multiple inner folds.
    for k in range(3):
        train_df = splits[splits["outer_fold"] != k]
        for _, grp in train_df.groupby("cluster_id"):
            assert grp[f"inner_fold_{k}"].nunique() == 1

    pq_path = save_splits(splits, tmp_path / "splits.parquet")
    reloaded = load_splits(pq_path)
    assert len(reloaded) == 12


def test_select_topk_label_space_is_ancestor_closed_and_serializable(
    small_obo: Path, tmp_path: Path
) -> None:
    graph = GOGraph.from_obo(small_obo)
    terms_file = tmp_path / "terms.tsv"
    terms_file.write_text(
        "EntryID\tterm\taspect\nP1\tGO:0000004\tP\nP2\tGO:0000003\tP\n",
        encoding="utf-8",
    )
    labels, _ = build_label_matrix(read_annotations(terms_file), graph)
    ia = {"GO:0000001": 0.0, "GO:0000002": 1.0, "GO:0000003": 2.0, "GO:0000004": 3.0}

    space = select_topk_label_space(
        graph, labels, ia, namespace="biological_process", top_k=2, ensure_ancestor_closed=True
    )
    # Propagate max must accept the selected indices without raising.
    graph.propagate_max(np.zeros((2, len(space.graph_indices))), np.array(space.graph_indices))
    assert 0.0 < space.ia_coverage_annotations <= 1.0

    saved = save_label_spaces({"biological_process": space}, tmp_path / "space.json")
    loaded = load_label_spaces(saved)
    assert loaded["biological_process"].term_ids == space.term_ids


def test_sparse_protein_dataset() -> None:
    emb = np.arange(12, dtype=np.float32).reshape(4, 3)
    labels = sp.csr_matrix(np.eye(4, dtype=bool))
    ds = ProteinEmbeddingDataset(emb, labels, indices=np.array([1, 3]))
    assert len(ds) == 2
    x, y = ds[0]
    assert x.shape == (3,)
    assert y.sum().item() == 1.0
