"""Discovery and pooling of run artifacts under ``results/runs`` for stage 6 reporting."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from rl_f1max.data.go_graph import GOGraph
from rl_f1max.utils.naming import (
    BASE_GROUP,
    BASE_RAW_METHOD,
    BASELINE_SCORE_METHODS,
    BASELINES_GROUP,
    oof_dir_name,
    run_dir_name,
)

METRICS_GLOB = "*/seed_*/metrics.csv"
_REQUIRED_METRICS_COLUMNS = {"base_model", "method", "namespace", "fmax", "coverage"}

# Methods compared against every RL method by ``infer_comparisons``.
_INFERRED_REFERENCES: tuple[tuple[str, str], ...] = (
    ("global_tau", "Global tau"),
    ("per_class_tau", "Per-class tau"),
    ("supervised_oracle", "Supervised oracle"),
)


# --------------------------------------------------------------------------- metrics discovery


def discover_metrics_files(runs_dir: str | Path) -> list[Path]:
    """Return every ``{runs_dir}/*/seed_*/metrics.csv`` (stages 3, 4 and 5), sorted."""
    return sorted(Path(runs_dir).glob(METRICS_GLOB))


def load_metrics(paths: Iterable[str | Path]) -> pd.DataFrame:
    """Concatenate ``metrics.csv`` files and validate the unified schema.

    Raises:
        ValueError: If no file is given or a file lacks required columns (for example a
            legacy file written before the ``base_model`` column existed).
    """
    frames: list[pd.DataFrame] = []
    for path in paths:
        frame = pd.read_csv(path)
        missing = _REQUIRED_METRICS_COLUMNS - set(frame.columns)
        if missing:
            raise ValueError(f"{path} is missing metrics columns {sorted(missing)}")
        frames.append(frame)
    if not frames:
        raise ValueError("no metrics.csv files found")
    return pd.concat(frames, ignore_index=True)


# --------------------------------------------------------------------------- history pooling


def _concat_histories(
    files: Sequence[Path], *, keys: Mapping[Path, dict[str, int]]
) -> pd.DataFrame:
    frames = []
    for path in files:
        frame = pd.read_csv(path)
        for col, value in keys[path].items():
            if col not in frame.columns:
                frame[col] = value
        frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def load_rl_histories(runs_dir: str | Path, run_name: str) -> pd.DataFrame:
    """Load all ``rl_history.csv`` of one RL run across seeds and outer folds.

    Returns:
        DataFrame with the history columns plus ``seed`` and ``outer_fold``. Empty if the
        run has no history files.
    """
    files = sorted((Path(runs_dir) / run_name).glob("seed_*/outer_*/rl_history.csv"))
    keys = {
        f: {
            "seed": int(f.parents[1].name.split("_")[-1]),
            "outer_fold": int(f.parent.name.split("_")[-1]),
        }
        for f in files
    }
    return _concat_histories(files, keys=keys)


def load_base_histories(runs_dir: str | Path) -> dict[str, pd.DataFrame]:
    """Load ``history.csv`` of every stage 3 run, keyed by run directory name."""
    out: dict[str, pd.DataFrame] = {}
    for run in sorted(Path(runs_dir).glob(f"*__{BASE_GROUP}_*")):
        files = sorted(run.glob("seed_*/history.csv"))
        if files:
            out[run.name] = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    return out


def mean_std_by_epoch(history: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """Aggregate histories by ``epoch``: mean in ``col`` and std in ``col_std`` (NaN-aware)."""
    grouped = history.groupby("epoch")[list(columns)]
    mean = grouped.mean()
    std = grouped.std().fillna(0.0).add_suffix("_std")
    return pd.concat([mean, std], axis=1).reset_index()


# --------------------------------------------------------------------------- comparisons


@dataclass(frozen=True)
class ComparisonSpec:
    """Paired comparison of method ``method_a`` on ``base_a`` versus ``method_b`` on ``base_b``."""

    name: str
    base_a: str
    method_a: str
    base_b: str
    method_b: str


def parse_comparisons(raw: Sequence[Mapping[str, Any]] | None) -> list[ComparisonSpec]:
    """Parse the ``comparisons`` list of ``configs/evaluation.yaml``.

    Each item has the form ``{name, a: {base_model, method}, b: {base_model, method}}``.
    """
    specs: list[ComparisonSpec] = []
    for item in raw or []:
        try:
            specs.append(
                ComparisonSpec(
                    name=str(item["name"]),
                    base_a=str(item["a"]["base_model"]),
                    method_a=str(item["a"]["method"]),
                    base_b=str(item["b"]["base_model"]),
                    method_b=str(item["b"]["method"]),
                )
            )
        except (KeyError, TypeError) as exc:
            raise ValueError(f"invalid comparison entry {dict(item)!r}: {exc!r}") from exc
    return specs


def infer_comparisons(metrics: pd.DataFrame) -> list[ComparisonSpec]:
    """Compare each non-ablation ``rl_*`` method with the post-hoc baselines per base model."""
    specs: list[ComparisonSpec] = []
    present = set(zip(metrics["base_model"], metrics["method"], strict=True))
    for base_model in sorted(metrics["base_model"].unique()):
        rl_methods = sorted(
            m
            for m in metrics.loc[metrics["base_model"] == base_model, "method"].unique()
            if str(m).startswith("rl_") and "__" not in str(m)
        )
        for rl in rl_methods:
            for ref, label in _INFERRED_REFERENCES:
                if (base_model, ref) in present:
                    specs.append(
                        ComparisonSpec(
                            f"{base_model}: {rl} vs {label}", base_model, rl, base_model, ref
                        )
                    )
    return specs


# --------------------------------------------------------------------------- score pooling


def method_run_dir(runs_dir: str | Path, base_model: str, method: str, namespace: str) -> Path:
    """Return the run directory that stores per-fold scores of ``method``."""
    if method in BASELINE_SCORE_METHODS:
        group = BASELINES_GROUP
    elif method == BASE_RAW_METHOD:
        group = BASE_GROUP
    else:
        group = method
    return Path(runs_dir) / run_dir_name(base_model, group, namespace)


def fold_scores_path(
    runs_dir: str | Path,
    base_model: str,
    method: str,
    namespace: str,
    seed: int,
    outer_fold: int,
) -> Path:
    """Path of the saved test scores of ``method`` for one ``(seed, outer_fold)``.

    ``base_raw`` has no saved scores; use :func:`pool_outer_folds`, which recomputes them.
    """
    fold_dir = method_run_dir(runs_dir, base_model, method, namespace) / f"seed_{seed}"
    fold_dir = fold_dir / f"outer_{outer_fold}"
    if method in BASELINE_SCORE_METHODS:
        return fold_dir / f"{method}_scores.npy"
    return fold_dir / "test_scores.npy"


@dataclass(frozen=True)
class PooledScores:
    """Test scores of all outer folds of one seed, concatenated in outer-fold order.

    Attributes:
        scores: Propagated scores ``(n_test_total, K)``.
        test_indices: Global row indices of the pooled proteins, aligned with ``scores``.
    """

    scores: np.ndarray
    test_indices: np.ndarray


def pool_outer_folds(
    *,
    runs_dir: str | Path,
    oof_root: str | Path,
    base_model: str,
    method: str,
    namespace: str,
    seed: int,
    graph: GOGraph | None = None,
    topk_graph_indices: np.ndarray | None = None,
) -> PooledScores:
    """Concatenate per-outer-fold test scores of one method and seed.

    Args:
        runs_dir: Root of stage 4/5 runs.
        oof_root: Root of stage 3 OOF arrays (holds ``test_indices.npy`` and ``test_probs.npy``).
        base_model: Base model name.
        method: Method name (see ``rl_f1max.utils.naming``).
        namespace: GO namespace.
        seed: Seed index.
        graph: Required for ``base_raw``.
        topk_graph_indices: Required for ``base_raw``.

    Returns:
        :class:`PooledScores` aligned by ``test_indices``.

    Raises:
        FileNotFoundError: If no outer folds exist or any per-fold file is missing.
    """
    seed_oof = Path(oof_root) / oof_dir_name(base_model, namespace) / f"seed_{seed}"
    outer_dirs = sorted(seed_oof.glob("outer_*"), key=lambda p: int(p.name.split("_")[-1]))
    if not outer_dirs:
        raise FileNotFoundError(f"no outer folds under {seed_oof}")

    score_parts: list[np.ndarray] = []
    index_parts: list[np.ndarray] = []
    for outer_dir in outer_dirs:
        outer_k = int(outer_dir.name.split("_")[-1])
        index_parts.append(np.load(outer_dir / "test_indices.npy"))
        if method == BASE_RAW_METHOD:
            if graph is None or topk_graph_indices is None:
                raise ValueError("graph and topk_graph_indices are required for base_raw")
            probs = np.load(outer_dir / "test_probs.npy")
            score_parts.append(graph.propagate_max(probs, topk_graph_indices))
        else:
            path = fold_scores_path(runs_dir, base_model, method, namespace, seed, outer_k)
            if not path.exists():
                raise FileNotFoundError(path)
            score_parts.append(np.load(path))
    return PooledScores(np.concatenate(score_parts, axis=0), np.concatenate(index_parts))
