"""Naming conventions for base models, methods, and run directories.

Conventions (see ``docs/01_architecture_and_structure.md``):

* ``base_model``: experiment name of a base network config, e.g. ``mlp_bce``.
* ``method``: post-hoc method name without base model or namespace, e.g. ``global_tau``,
  ``rl_depth`` or ``rl_depth__no_taxon``.
* Run directory: ``{base_model}__{group}_{namespace}`` where ``group`` is ``base``,
  ``baselines`` or the RL ``method``.
* OOF probability directory (large ``.npy`` files): ``{base_model}_{namespace}``.
"""

from __future__ import annotations

from pathlib import Path

BASE_RAW_METHOD = "base_raw"
BASELINES_GROUP = "baselines"
BASE_GROUP = "base"

# Methods produced by stage 4 that persist per-outer-fold ``{method}_scores.npy`` files.
BASELINE_SCORE_METHODS: tuple[str, ...] = (
    "global_tau",
    "per_class_tau",
    "per_depth_tau",
    "supervised_oracle",
)


def run_dir_name(base_model: str, group: str, namespace: str) -> str:
    """Return the run directory name ``{base_model}__{group}_{namespace}``."""
    return f"{base_model}__{group}_{namespace}"


def oof_dir_name(base_model: str, namespace: str) -> str:
    """Return the OOF probability directory name ``{base_model}_{namespace}``."""
    return f"{base_model}_{namespace}"


def base_model_from_oof_dir(oof_dir: str | Path, namespace: str) -> str:
    """Infer ``base_model`` from an OOF directory named ``{base_model}_{namespace}``.

    Args:
        oof_dir: Path to the OOF directory (the ``--oof-dir`` argument of stages 4 and 5).
        namespace: GO namespace the directory was produced for.

    Returns:
        The base model name.

    Raises:
        ValueError: If the directory name does not end with ``_{namespace}``.
    """
    name = Path(oof_dir).name
    suffix = f"_{namespace}"
    if not name.endswith(suffix) or len(name) == len(suffix):
        raise ValueError(
            f"cannot infer base_model from OOF directory {name!r}: expected "
            f"'<base_model>{suffix}'. Pass --base-model explicitly."
        )
    return name[: -len(suffix)]


def resolve_base_model(cli_value: str | None, oof_dir: str | Path, namespace: str) -> str:
    """Return ``--base-model`` if given, otherwise infer it from ``oof_dir``."""
    if cli_value:
        return cli_value
    return base_model_from_oof_dir(oof_dir, namespace)
