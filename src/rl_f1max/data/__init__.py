"""Ontology, annotation, sequence, embedding, splitting, and dataset utilities."""

from rl_f1max.data.annotations import build_label_matrix, ia_weights, read_annotations, read_ia
from rl_f1max.data.dataset import ProteinEmbeddingDataset
from rl_f1max.data.embeddings import EmbeddingStore, load_embeddings
from rl_f1max.data.fasta import parse_protein_id, read_fasta_lengths, read_taxonomy
from rl_f1max.data.go_graph import DEFAULT_RELATIONS, GOGraph
from rl_f1max.data.label_space import (
    NamespaceLabelSpace,
    load_label_spaces,
    save_label_spaces,
    select_topk_label_space,
)
from rl_f1max.data.splitting import (
    build_nested_splits,
    load_splits,
    read_mmseqs_clusters,
    run_mmseqs_clustering,
    save_splits,
)

__all__ = [
    "DEFAULT_RELATIONS",
    "EmbeddingStore",
    "GOGraph",
    "NamespaceLabelSpace",
    "ProteinEmbeddingDataset",
    "build_label_matrix",
    "build_nested_splits",
    "ia_weights",
    "load_embeddings",
    "load_label_spaces",
    "load_splits",
    "parse_protein_id",
    "read_annotations",
    "read_fasta_lengths",
    "read_ia",
    "read_mmseqs_clusters",
    "read_taxonomy",
    "run_mmseqs_clustering",
    "save_label_spaces",
    "save_splits",
    "select_topk_label_space",
]
