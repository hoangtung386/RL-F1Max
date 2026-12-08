"""Precomputed protein embedding loading and ID alignment."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class EmbeddingStore:
    """Memory-mapped or in-memory embedding matrix paired with ordered protein IDs.

    Attributes:
        matrix: Array of shape ``(n_proteins, embedding_dim)``.
        protein_ids: Tuple of protein IDs matching the row order of ``matrix``.
        metadata: Provenance metadata (model name, pooling, truncation length).
    """

    matrix: np.ndarray
    protein_ids: tuple[str, ...]
    metadata: dict[str, Any]

    def __post_init__(self) -> None:
        """Validate row alignment between embeddings and IDs."""
        if self.matrix.ndim != 2 or self.matrix.shape[0] != len(self.protein_ids):
            raise ValueError("matrix rows must match len(protein_ids)")

    def align_to(self, target_ids: list[str] | tuple[str, ...]) -> np.ndarray:
        """Return an embedding array aligned to ``target_ids``.

        Args:
            target_ids: Desired ordered protein identifiers.

        Returns:
            Float32 array of shape ``(len(target_ids), embedding_dim)``.

        Raises:
            KeyError: If any requested protein ID is missing from the store.
        """
        index = {pid: i for i, pid in enumerate(self.protein_ids)}
        missing = [pid for pid in target_ids if pid not in index]
        if missing:
            raise KeyError(f"{len(missing)} protein IDs missing from embeddings: {missing[:5]}")
        row_idx = np.asarray([index[pid] for pid in target_ids], dtype=np.int64)
        return np.asarray(self.matrix[row_idx], dtype=np.float32)


def load_embeddings(
    embeddings_path: str | Path,
    ids_path: str | Path,
    *,
    metadata_path: str | Path | None = None,
    mmap: bool = True,
) -> EmbeddingStore:
    """Load precomputed ``.npy`` embeddings and accompanying protein ID list.

    Args:
        embeddings_path: Path to ``.npy`` matrix of shape ``(N, D)``.
        ids_path: Path to text file (one protein ID per line) or ``.npy`` string array.
        metadata_path: Optional JSON file recording model name, pooling, and source.
        mmap: If True, open the ``.npy`` matrix read-only via memory mapping.

    Returns:
        Loaded :class:`EmbeddingStore`.
    """
    emb_path = Path(embeddings_path)
    id_path = Path(ids_path)
    matrix = np.load(emb_path, mmap_mode="r" if mmap else None)

    if id_path.suffix == ".npy":
        protein_ids = tuple(str(x) for x in np.load(id_path, allow_pickle=False).tolist())
    else:
        protein_ids = tuple(
            line.strip()
            for line in id_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )

    metadata: dict[str, Any] = {}
    if metadata_path is not None and Path(metadata_path).exists():
        metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8"))

    return EmbeddingStore(matrix=matrix, protein_ids=protein_ids, metadata=metadata)
