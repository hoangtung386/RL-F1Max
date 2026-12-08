"""FASTA sequence metadata and taxonomy TSV readers."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def parse_protein_id(header: str) -> str:
    """Extract the canonical UniProt accession ID from a FASTA header line.

    Supports both UniProt pipe-delimited headers (``>sp|P12345|NAME ...``) and
    plain headers (``>P12345 ...``).

    Args:
        header: Raw FASTA header line (with or without leading ``>``).

    Returns:
        Canonical protein identifier string.
    """
    token = header.lstrip(">").strip().split()[0]
    parts = token.split("|")
    if len(parts) >= 2 and parts[1]:
        return parts[1]
    return token


def read_fasta_lengths(path: str | Path) -> dict[str, int]:
    """Read protein sequence lengths from a FASTA file without storing full sequences.

    Args:
        path: Path to a FASTA file.

    Returns:
        Mapping from canonical protein ID to amino-acid sequence length.
    """
    lengths: dict[str, int] = {}
    current_id: str | None = None
    current_len = 0

    with open(path, encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current_id is not None:
                    lengths[current_id] = current_len
                current_id = parse_protein_id(line)
                current_len = 0
            elif current_id is not None:
                current_len += len(line)

    if current_id is not None:
        lengths[current_id] = current_len
    return lengths


def read_taxonomy(path: str | Path) -> dict[str, str]:
    """Read a CAFA taxonomy TSV mapping protein IDs to NCBI taxon IDs.

    Accepts files with or without a header row (2 tab-separated columns).

    Args:
        path: Path to ``train_taxonomy.tsv``.

    Returns:
        Mapping from protein ID to taxon ID string.
    """
    frame = pd.read_csv(path, sep="\t", header=None, dtype=str)
    if frame.shape[1] < 2:
        raise ValueError("taxonomy file must have at least two tab-separated columns")
    first_val = str(frame.iloc[0, 0]).strip().lower()
    if first_val in {"entryid", "protein_id", "id"}:
        frame = frame.iloc[1:].reset_index(drop=True)
    return dict(zip(frame.iloc[:, 0].str.strip(), frame.iloc[:, 1].str.strip(), strict=True))
