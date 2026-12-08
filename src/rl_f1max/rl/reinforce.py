"""REINFORCE policy-gradient agent with multi-sample RLOO + R_global variance reduction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from rl_f1max.config.schemas import RLConfig
from rl_f1max.rl.environment import ContextualBanditEnv
from rl_f1max.rl.policy_network import BetaPolicyNetwork


@dataclass(frozen=True)
class REINFORCEStepMetrics:
    """Diagnostics produced by one REINFORCE mini-batch update."""

    policy_loss: float
    mean_reward: float
    mean_advantage: float
    mean_entropy: float
    grad_norm: float
    empty_pred_rate: float
    mean_tau: float


class REINFORCEAgent:
    """REINFORCE optimizer wrapping a :class:`BetaPolicyNetwork`."""

    def __init__(
        self,
        policy: BetaPolicyNetwork,
        config: RLConfig,
        *,
        device: str | torch.device | None = None,
    ) -> None:
        """Initialize the REINFORCE agent.

        Args:
            policy: Beta policy network to optimize.
            config: RL hyperparameters.
            device: Target compute device.
        """
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.policy = policy.to(self.device)
        self.config = config
        self.optimizer = torch.optim.AdamW(
            self.policy.parameters(),
            lr=config.lr,
            weight_decay=config.weight_decay,
        )

    def update_step(
        self,
        env: ContextualBanditEnv,
        batch_indices: np.ndarray,
        *,
        entropy_coef: float,
    ) -> REINFORCEStepMetrics:
        """Perform one policy-gradient update on a batch of proteins.

        When ``config.n_action_samples > 1``, draws ``M`` independent actions per
        protein and blends the per-protein global baseline ``R_global`` with the
        unbiased leave-one-out (RLOO) mean reward across the other ``M - 1`` samples.

        Args:
            env: Contextual bandit environment.
            batch_indices: 1-D array of protein indices in ``env``.
            entropy_coef: Current entropy regularization weight.

        Returns:
            :class:`REINFORCEStepMetrics` for logging and convergence curves.
        """
        self.policy.train()
        states = torch.as_tensor(env.states[batch_indices], dtype=torch.float32, device=self.device)
        n_samples = self.config.n_action_samples
        unit_actions, log_probs, entropies = self.policy.sample(states, n_samples=n_samples)

        if n_samples == 1:
            step_res = env.step(batch_indices, unit_actions.detach().cpu().numpy())
            raw_adv = step_res.advantages
            mean_reward = float(np.mean(step_res.rewards))
            empty_rate = step_res.empty_pred_rate
            mean_tau = step_res.mean_tau
            adv = torch.as_tensor(raw_adv, dtype=torch.float32, device=self.device)
        else:
            # Vectorize all M * B evaluations in a single environment step.
            b_size = len(batch_indices)
            act_dim = unit_actions.shape[-1]
            tiled_idx = np.tile(batch_indices, n_samples)
            flat_actions = unit_actions.detach().cpu().numpy().reshape(n_samples * b_size, act_dim)
            step_res = env.step(tiled_idx, flat_actions)

            rewards_mb = step_res.rewards.reshape(n_samples, b_size)
            r_global_b = env.r_global[batch_indices][None, :]
            # Leave-one-out mean across the M samples reduces gradient variance without bias.
            sum_r = rewards_mb.sum(axis=0, keepdims=True)
            rloo_baseline = (sum_r - rewards_mb) / float(n_samples - 1)
            blended_baseline = 0.5 * r_global_b + 0.5 * rloo_baseline
            raw_adv = (rewards_mb - blended_baseline).astype(np.float32)

            mean_reward = float(np.mean(rewards_mb))
            empty_rate = step_res.empty_pred_rate
            mean_tau = step_res.mean_tau
            adv = torch.as_tensor(raw_adv, dtype=torch.float32, device=self.device)

        if self.config.normalize_advantage and adv.numel() > 1:
            adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
        if self.config.advantage_clip is not None:
            bound = float(self.config.advantage_clip)
            adv = adv.clamp(-bound, bound)

        policy_loss = -(adv.detach() * log_probs).mean() - float(entropy_coef) * entropies.mean()

        self.optimizer.zero_grad(set_to_none=True)
        policy_loss.backward()
        grad_norm = float(
            nn.utils.clip_grad_norm_(self.policy.parameters(), self.config.grad_clip).item()
            if self.config.grad_clip > 0
            else 0.0
        )
        self.optimizer.step()

        return REINFORCEStepMetrics(
            policy_loss=float(policy_loss.item()),
            mean_reward=mean_reward,
            mean_advantage=float(np.mean(raw_adv)),
            mean_entropy=float(entropies.mean().item()),
            grad_norm=grad_norm,
            empty_pred_rate=empty_rate,
            mean_tau=mean_tau,
        )

    @torch.no_grad()
    def predict_unit_actions(self, states: np.ndarray, batch_size: int = 1024) -> np.ndarray:
        """Run deterministic policy inference over a state matrix.

        Args:
            states: Standardized state matrix ``(N, state_dim)``.
            batch_size: Inference chunk size.

        Returns:
            Float32 array of normalized actions in ``(0, 1)``, shape ``(N, action_dim)``.
        """
        self.policy.eval()
        outputs: list[np.ndarray] = []
        for start in range(0, states.shape[0], batch_size):
            x = torch.as_tensor(
                states[start : start + batch_size], dtype=torch.float32, device=self.device
            )
            outputs.append(self.policy.deterministic_action(x).cpu().numpy().astype(np.float32))
        return np.concatenate(outputs, axis=0)
