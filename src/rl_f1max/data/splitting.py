"""Sequence-similarity clustering (MMseqs2) and fixed nested GroupKFold splits."""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold


def run_mmseqs_clustering(
    fasta_path: str | Path,
    output_prefix: str | Path,
    tmp_dir: str | Path,
    *,
    min_seq_id: float = 0.3,
    coverage: float = 0.8,
    threads: int = 4,
) -> Path:
    """Run ``mmseqs easy-cluster`` to group homologous proteins.

    Args:
        fasta_path: Input protein FASTA file.
        output_prefix: Prefix for MMseqs2 output files.
        tmp_dir: Temporary working directory for MMseqs2.
        min_seq_id: Minimum sequence identity threshold (default 0.3).
        coverage: Minimum alignment coverage.
        threads: Number of CPU threads.

    Returns:
        Path to the generated ``<output_prefix>_cluster.tsv`` file.

    Raises:
        RuntimeError: If the ``mmseqs`` binary is not found on PATH.
    """
    if shutil.which("mmseqs") is None:
        raise RuntimeError(
            "mmseqs executable not found on PATH; install MMseqs2 or pass an existing cluster TSV."
        )
    Path(tmp_dir).mkdir(parents=True, exist_ok=True)
    Path(output_prefix).parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "mmseqs",
        "easy-cluster",
        str(fasta_path),
        str(output_prefix),
        str(tmp_dir),
        "--min-seq-id",
        str(min_seq_id),
        "-c",
        str(coverage),
        "--threads",
        str(threads),
    ]
    subprocess.run(cmd, check=True)
    return Path(f"{output_prefix}_cluster.tsv")


def read_mmseqs_clusters(path: str | Path) -> dict[str, str]:
    """Read an MMseqs2 two-column cluster TSV (representative, member).

    Args:
        path: Path to ``*_cluster.tsv``.

    Returns:
        Mapping from member protein ID to cluster representative ID.
    """
    frame = pd.read_csv(path, sep="\t", header=None, names=["cluster_id", "protein_id"], dtype=str)
    return dict(zip(frame["protein_id"].str.strip(), frame["cluster_id"].str.strip(), strict=True))


def build_nested_splits(
    protein_ids: list[str] | tuple[str, ...],
    cluster_map: Mapping[str, str],
    *,
    n_outer_folds: int = 5,
    n_inner_folds: int = 4,
    taxon_map: Mapping[str, str] | None = None,
    length_map: Mapping[str, int] | None = None,
) -> pd.DataFrame:
    """Create fixed outer and nested inner GroupKFold splits by sequence cluster.

    Proteins sharing the same ``cluster_id`` are guaranteed to stay in the same
    outer fold and in the same inner fold, preventing homology leakage.

    Args:
        protein_ids: Ordered protein identifiers.
        cluster_map: Mapping from protein ID to sequence-similarity cluster ID.
            Proteins absent from ``cluster_map`` become singleton clusters.
        n_outer_folds: Number of outer CV folds.
        n_inner_folds: Number of inner CV folds per outer training split.
        taxon_map: Optional mapping from protein ID to NCBI taxon ID.
        length_map: Optional mapping from protein ID to sequence length.

    Returns:
        DataFrame with columns ``protein_id``, ``cluster_id``, ``taxon_id``,
        ``seq_len``, ``outer_fold``, and ``inner_fold_0 .. inner_fold_{K-1}``.
    """
    n = len(protein_ids)
    clusters = np.asarray([cluster_map.get(pid, pid) for pid in protein_ids], dtype=object)
    unique_clusters = np.unique(clusters)
    if len(unique_clusters) < n_outer_folds:
        raise ValueError(
            f"need at least {n_outer_folds} clusters for outer CV, found {len(unique_clusters)}"
        )

    outer_folds = np.full(n, -1, dtype=np.int64)
    dummy_x = np.zeros((n, 1), dtype=np.float32)
    outer_cv = GroupKFold(n_splits=n_outer_folds)
    for fold_idx, (_, val_idx) in enumerate(outer_cv.split(dummy_x, groups=clusters)):
        outer_folds[val_idx] = fold_idx

    data: dict[str, object] = {
        "protein_id": list(protein_ids),
        "cluster_id": clusters.tolist(),
        "taxon_id": [
            taxon_map.get(pid, "unknown") if taxon_map else "unknown" for pid in protein_ids
        ],
        "seq_len": [int(length_map.get(pid, 0)) if length_map else 0 for pid in protein_ids],
        "outer_fold": outer_folds,
    }

    for k in range(n_outer_folds):
        train_mask = outer_folds != k
        train_indices = np.flatnonzero(train_mask)
        train_clusters = clusters[train_indices]
        inner_col = np.full(n, -1, dtype=np.int64)
        inner_cv = GroupKFold(n_splits=n_inner_folds)
        for inner_idx, (_, inner_val_rel) in enumerate(
            inner_cv.split(dummy_x[train_indices], groups=train_clusters)
        ):
            inner_col[train_indices[inner_val_rel]] = inner_idx
        data[f"inner_fold_{k}"] = inner_col

    return pd.DataFrame(data)


def save_splits(frame: pd.DataFrame, path: str | Path) -> Path:
    """Persist the fixed split table to Parquet (or CSV if extension is ``.csv``).

    Args:
        frame: Split DataFrame produced by :func:`build_nested_splits`.
        path: Output file path.

    Returns:
        Path to the saved file.
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.suffix == ".csv":
        frame.to_csv(out_path, index=False)
    else:
        frame.to_parquet(out_path, index=False)
    return out_path


def load_splits(path: str | Path) -> pd.DataFrame:
    """Load the fixed split table from Parquet or CSV.

    Args:
        path: Path to ``splits.parquet`` (or ``.csv``).

    Returns:
        Split DataFrame.
    """
    in_path = Path(path)
    if in_path.suffix == ".csv":
        return pd.read_csv(in_path, dtype={"protein_id": str, "cluster_id": str, "taxon_id": str})
    return pd.read_parquet(in_path)
