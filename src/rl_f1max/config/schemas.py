"""Typed configuration dataclasses with validation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class PathsConfig:
    """Repository-relative paths to raw, processed, and output directories.

    Attributes:
        dataset_dir: Root directory for read-only Kaggle dataset files.
        raw_train_sequences: Path to training FASTA file.
        raw_train_terms: Path to unpropagated training annotations TSV.
        raw_train_taxonomy: Path to training taxonomy TSV.
        raw_obo: Path to Gene Ontology OBO file.
        raw_ia: Path to Information Accretion weights TSV.
        raw_test_sequences: Path to unlabeled test FASTA file.
        embeddings_dir: Directory containing precomputed protein embeddings.
        processed_dir: Directory for processed splits, labels, and mappings.
        oof_predictions_dir: Directory storing nested OOF and outer-test scores.
        results_dir: Root directory for experiment artifacts.
        eda_dir: Directory for EDA tables and figures.
        runs_dir: Directory for per-run logs, checkpoints, and manifests.
        paper_dir: Directory for final paper tables and figures.
    """

    dataset_dir: Path = Path("dataset")
    raw_train_sequences: Path = Path("dataset/Train/train_sequences.fasta")
    raw_train_terms: Path = Path("dataset/Train/train_terms.tsv")
    raw_train_taxonomy: Path = Path("dataset/Train/train_taxonomy.tsv")
    raw_obo: Path = Path("dataset/Train/go-basic.obo")
    raw_ia: Path = Path("dataset/IA.tsv")
    raw_test_sequences: Path = Path("dataset/Test/testsuperset.fasta")
    embeddings_dir: Path = Path("data/embeddings")
    processed_dir: Path = Path("data/processed")
    oof_predictions_dir: Path = Path("data/oof_predictions")
    results_dir: Path = Path("results")
    eda_dir: Path = Path("results/eda")
    runs_dir: Path = Path("results/runs")
    paper_dir: Path = Path("results/paper")

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> PathsConfig:
        """Build a PathsConfig from a parsed YAML dictionary.

        Args:
            raw: Mapping of path field names to string or Path values.

        Returns:
            Validated PathsConfig instance.
        """
        defaults = cls()
        return cls(
            **{k: Path(raw.get(k, getattr(defaults, k))) for k in defaults.__dataclass_fields__}
        )


@dataclass(frozen=True)
class DataConfig:
    """Configuration for ontology parsing, label space selection, and splitting.

    Attributes:
        obo_relations: OBO relation types kept during propagation.
        top_k_per_namespace: Prediction vocabulary size K per GO namespace.
        depth_bin_edges: Inclusive upper bounds defining GO depth bins.
        min_seq_id: MMseqs2 sequence identity threshold for clustering.
        n_outer_folds: Number of outer CV folds.
        n_inner_folds: Number of inner CV folds for nested OOF.
        pca_dim: Number of PCA components for embedding compression in policy state.
        top_taxa: Number of most frequent taxa encoded as one-hot features.
    """

    obo_relations: tuple[str, ...] = ("is_a", "part_of")
    top_k_per_namespace: dict[str, int] = field(
        default_factory=lambda: {
            "biological_process": 1500,
            "cellular_component": 500,
            "molecular_function": 500,
        }
    )
    depth_bin_edges: tuple[int, ...] = (2, 4, 6)
    min_seq_id: float = 0.3
    n_outer_folds: int = 5
    n_inner_folds: int = 4
    pca_dim: int = 64
    top_taxa: int = 32

    def __post_init__(self) -> None:
        """Validate numeric ranges."""
        if self.n_outer_folds < 2 or self.n_inner_folds < 2:
            raise ValueError("n_outer_folds and n_inner_folds must be at least 2")
        if not 0.0 < self.min_seq_id <= 1.0:
            raise ValueError("min_seq_id must be in (0, 1]")
        if self.pca_dim < 1 or self.top_taxa < 1:
            raise ValueError("pca_dim and top_taxa must be positive")


@dataclass(frozen=True)
class TrainingConfig:
    """Hyperparameters for base neural model training.

    Attributes:
        seeds: Random seeds evaluated across outer folds.
        batch_size: Mini-batch size for training.
        eval_batch_size: Mini-batch size for validation/inference.
        epochs: Maximum number of training epochs.
        lr: Initial learning rate for AdamW.
        weight_decay: Weight decay coefficient.
        grad_clip: Maximum gradient L2 norm.
        early_stopping_patience: Epochs without OOF Fmax improvement before stopping.
        use_amp: Enable automatic mixed precision on CUDA devices.
        num_workers: PyTorch DataLoader worker count.
        init_prior_bias: Initialize output bias to log-odds of training label frequencies.
    """

    seeds: tuple[int, ...] = (0, 1, 2)
    batch_size: int = 256
    eval_batch_size: int = 512
    epochs: int = 30
    lr: float = 1e-3
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    early_stopping_patience: int = 5
    use_amp: bool = True
    num_workers: int = 0
    init_prior_bias: bool = True


@dataclass(frozen=True)
class RLConfig:
    """Hyperparameters for the REINFORCE Beta contextual bandit policy.

    Attributes:
        action_mode: Either ``scalar`` (Action A) or ``per_depth`` (Action B).
        tau_min: Lower bound of valid threshold predictions.
        tau_max: Upper bound of valid threshold predictions.
        temperature: Calibration temperature T for converting thresholds to scores.
        use_tpr_in_reward: Whether to apply True Path Rule inside the per-protein reward.
        hidden_dims: Hidden layer widths of the Beta policy network.
        dropout: Dropout probability in the policy MLP.
        batch_size: Number of proteins sampled per policy gradient update.
        epochs: Number of passes over the OOF training set.
        lr: Policy optimizer learning rate.
        weight_decay: Weight decay for AdamW.
        grad_clip: Gradient clipping norm.
        entropy_coef: Initial entropy regularization weight.
        entropy_coef_end: Final entropy regularization weight after linear decay.
        normalize_advantage: Whether to standardize advantages within each batch.
        advantage_clip: Optional symmetric clipping bound on advantages.
        eval_every: Evaluate OOF Fmax every N epochs.
        n_action_samples: Number of Monte Carlo actions sampled per protein (RLOO).
        warm_start_global: Center the initial Beta policy around ``tau_global``.
        init_concentration: Initial Beta extra concentration around ``tau_global``.
    """

    action_mode: str = "per_depth"
    tau_min: float = 0.05
    tau_max: float = 0.95
    temperature: float = 1.0
    use_tpr_in_reward: bool = True
    hidden_dims: tuple[int, ...] = (128, 64)
    dropout: float = 0.1
    batch_size: int = 256
    epochs: int = 40
    lr: float = 5e-4
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    entropy_coef: float = 0.01
    entropy_coef_end: float = 0.001
    normalize_advantage: bool = True
    advantage_clip: float | None = 5.0
    eval_every: int = 1
    n_action_samples: int = 4
    warm_start_global: bool = True
    init_concentration: float = 12.0

    def __post_init__(self) -> None:
        """Validate action mode, threshold bounds, and sampling parameters."""
        if self.action_mode not in ("scalar", "per_depth"):
            raise ValueError(f"unsupported action_mode: {self.action_mode!r}")
        if not 0.0 < self.tau_min < self.tau_max < 1.0:
            raise ValueError("must satisfy 0 < tau_min < tau_max < 1")
        if self.temperature <= 0.0:
            raise ValueError("temperature must be strictly positive")
        if self.n_action_samples < 1:
            raise ValueError("n_action_samples must be at least 1")
        if self.init_concentration <= 0.0:
            raise ValueError("init_concentration must be strictly positive")
