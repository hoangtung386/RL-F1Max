"""RL policy trainer that selects checkpoints strictly by OOF IA-weighted Fmax."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch

from rl_f1max.config.schemas import RLConfig
from rl_f1max.data.go_graph import GOGraph
from rl_f1max.evaluation.fmax import weighted_fmax
from rl_f1max.rl.calibration import calibrate_and_propagate
from rl_f1max.rl.environment import ContextualBanditEnv
from rl_f1max.rl.reinforce import REINFORCEAgent


@dataclass(frozen=True)
class RLHistoryRow:
    """Training and validation metrics recorded at each RL epoch (for Figure 2)."""

    epoch: int
    policy_loss: float
    mean_reward: float
    mean_advantage: float
    mean_entropy: float
    val_fmax: float
    val_coverage: float
    mean_tau: float


@dataclass
class RLTrainResult:
    """Outcome of training a REINFORCE threshold policy on one fold."""

    best_state_dict: dict[str, torch.Tensor]
    best_epoch: int
    best_val_fmax: float
    best_val_coverage: float
    history: list[RLHistoryRow]


class RLTrainer:
    """Trains :class:`REINFORCEAgent` and selects the best policy by validation OOF Fmax."""

    def __init__(self, agent: REINFORCEAgent, config: RLConfig) -> None:
        """Initialize the RL trainer.

        Args:
            agent: Configured REINFORCE agent.
            config: RL training hyperparameters.
        """
        self.agent = agent
        self.config = config

    def _entropy_coef(self, epoch: int) -> float:
        """Linearly anneal the entropy bonus from ``entropy_coef`` to ``entropy_coef_end``."""
        if self.config.epochs <= 1:
            return self.config.entropy_coef
        progress = (epoch - 1) / float(self.config.epochs - 1)
        return self.config.entropy_coef + progress * (
            self.config.entropy_coef_end - self.config.entropy_coef
        )

    def _eval_validation(
        self,
        train_env: ContextualBanditEnv,
        val_states: np.ndarray,
        val_probs: np.ndarray,
        val_truth_topk: np.ndarray,
        topk_ia_weights: np.ndarray,
        graph: GOGraph,
        topk_graph_indices: np.ndarray,
        val_full_gt_weights: np.ndarray | None,
    ) -> tuple[float, float, float]:
        """Evaluate the deterministic policy on validation OOF using IA-weighted Fmax.

        Returns:
            ``(fmax, coverage, mean_tau)`` where ``mean_tau`` is the mean predicted threshold.
        """
        val_u = self.agent.predict_unit_actions(val_states)
        val_tau_compact = train_env.action_space.unit_to_tau(val_u)
        val_tau_terms = train_env.action_space.expand_to_terms(val_tau_compact, val_probs.shape[1])
        val_scores = calibrate_and_propagate(
            val_probs,
            val_tau_terms,
            graph,
            topk_graph_indices,
            temperature=self.config.temperature,
        )
        res = weighted_fmax(
            val_scores,
            val_truth_topk,
            topk_ia_weights,
            gt_weights=val_full_gt_weights,
        )
        return res.fmax, res.coverage, float(np.mean(val_tau_compact))

    def fit(
        self,
        train_env: ContextualBanditEnv,
        *,
        val_states: np.ndarray,
        val_probs: np.ndarray,
        val_truth_topk: np.ndarray,
        topk_ia_weights: np.ndarray,
        graph: GOGraph,
        topk_graph_indices: np.ndarray,
        val_full_gt_weights: np.ndarray | None = None,
        seed: int = 0,
    ) -> RLTrainResult:
        """Optimize the policy on ``train_env`` and select checkpoint by ``val`` Fmax.

        Warm-starts the Beta policy around ``train_env.global_threshold`` and evaluates
        epoch 0 before gradient steps so the selected checkpoint is never worse than
        the global threshold baseline on validation OOF.

        Args:
            train_env: Contextual bandit environment over RL-train proteins.
            val_states: Standardized states for RL-validation proteins.
            val_probs: OOF probabilities for RL-validation proteins.
            val_truth_topk: Propagated boolean ground truth on top-K terms for validation.
            topk_ia_weights: IA weights of top-K terms.
            graph: Gene Ontology DAG for True Path Rule max-propagation.
            topk_graph_indices: Ancestor-closed node indices for top-K columns.
            val_full_gt_weights: Optional full ground-truth IA weights for validation.
            seed: RNG seed for mini-batch shuffling.

        Returns:
            :class:`RLTrainResult` with weights selected strictly by highest OOF Fmax.
        """
        if self.config.warm_start_global:
            u_global = float(
                train_env.action_space.tau_to_unit(np.array([train_env.global_threshold]))[0]
            )
            self.agent.policy.initialize_near_unit_action(
                u_global, concentration=self.config.init_concentration
            )

        rng = np.random.default_rng(seed)
        n_train = train_env.num_proteins
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.agent.optimizer, T_max=max(1, self.config.epochs)
        )

        # Evaluate epoch 0 (warm-started at global_threshold) as the initial best checkpoint.
        init_fmax, init_cov, init_tau = self._eval_validation(
            train_env,
            val_states,
            val_probs,
            val_truth_topk,
            topk_ia_weights,
            graph,
            topk_graph_indices,
            val_full_gt_weights,
        )
        best_fmax = init_fmax
        best_cov = init_cov
        best_epoch = 0
        best_state = deepcopy(self.agent.policy.state_dict())
        # Epoch 0 is the warm-started policy before any gradient step (Figure 2 start point).
        # Training-side statistics do not exist yet and are recorded as NaN.
        nan = float("nan")
        history: list[RLHistoryRow] = [
            RLHistoryRow(
                epoch=0,
                policy_loss=nan,
                mean_reward=nan,
                mean_advantage=nan,
                mean_entropy=nan,
                val_fmax=init_fmax,
                val_coverage=init_cov,
                mean_tau=init_tau,
            )
        ]
        last_val_fmax = init_fmax
        last_val_cov = init_cov

        for epoch in range(1, self.config.epochs + 1):
            perm = rng.permutation(n_train)
            ent_coef = self._entropy_coef(epoch)
            losses: list[float] = []
            rewards: list[float] = []
            advs: list[float] = []
            entropies: list[float] = []
            taus: list[float] = []

            for start in range(0, n_train, self.config.batch_size):
                batch_idx = perm[start : start + self.config.batch_size]
                step_m = self.agent.update_step(train_env, batch_idx, entropy_coef=ent_coef)
                losses.append(step_m.policy_loss)
                rewards.append(step_m.mean_reward)
                advs.append(step_m.mean_advantage)
                entropies.append(step_m.mean_entropy)
                taus.append(step_m.mean_tau)

            scheduler.step()

            if epoch % self.config.eval_every == 0 or epoch == self.config.epochs:
                last_val_fmax, last_val_cov, _ = self._eval_validation(
                    train_env,
                    val_states,
                    val_probs,
                    val_truth_topk,
                    topk_ia_weights,
                    graph,
                    topk_graph_indices,
                    val_full_gt_weights,
                )
                if last_val_fmax > best_fmax:
                    best_fmax = last_val_fmax
                    best_cov = last_val_cov
                    best_epoch = epoch
                    best_state = deepcopy(self.agent.policy.state_dict())

            history.append(
                RLHistoryRow(
                    epoch=epoch,
                    policy_loss=float(np.mean(losses)),
                    mean_reward=float(np.mean(rewards)),
                    mean_advantage=float(np.mean(advs)),
                    mean_entropy=float(np.mean(entropies)),
                    val_fmax=last_val_fmax,
                    val_coverage=last_val_cov,
                    mean_tau=float(np.mean(taus)),
                )
            )

        self.agent.policy.load_state_dict(best_state)
        return RLTrainResult(
            best_state_dict=best_state,
            best_epoch=best_epoch,
            best_val_fmax=best_fmax,
            best_val_coverage=best_cov,
            history=history,
        )
