"""Proximal Policy Optimization trainer."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from training.buffer import RolloutBuffer, Transition
from training.networks import ActorCritic


@dataclass
class PPOStats:
    policy_loss: float
    value_loss: float
    entropy: float
    approx_kl: float
    clip_fraction: float


class PPOTrainer:
    def __init__(
        self,
        policy: ActorCritic,
        *,
        learning_rate: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_coef: float = 0.2,
        ent_coef: float = 0.01,
        vf_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        update_epochs: int = 4,
        minibatch_size: int = 256,
        device: torch.device | None = None,
    ) -> None:
        self.policy = policy
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_coef = clip_coef
        self.ent_coef = ent_coef
        self.vf_coef = vf_coef
        self.max_grad_norm = max_grad_norm
        self.update_epochs = update_epochs
        self.minibatch_size = minibatch_size
        self.device = device or torch.device("cpu")
        self.optimizer = torch.optim.Adam(policy.parameters(), lr=learning_rate)

    def update(
        self,
        buffer: RolloutBuffer,
        *,
        learning_rate: float | None = None,
    ) -> PPOStats:
        if learning_rate is not None:
            for group in self.optimizer.param_groups:
                group["lr"] = learning_rate

        advantages, returns = buffer.compute_gae(
            gamma=self.gamma,
            gae_lambda=self.gae_lambda,
        )

        policy_losses: list[float] = []
        value_losses: list[float] = []
        entropies: list[float] = []
        approx_kls: list[float] = []
        clip_fractions: list[float] = []

        for _ in range(self.update_epochs):
            for batch in buffer.minibatches(
                self.minibatch_size,
                advantages,
                returns,
                device=self.device,
            ):
                new_log_probs, entropy, values = self.policy.evaluate_batch(
                    {
                        "viewcone": batch["viewcone"],
                        "features": batch["features"],
                        "action_mask": batch["action_mask"],
                    },
                    batch["actions"],
                )

                log_ratio = new_log_probs - batch["old_log_probs"]
                ratio = torch.exp(log_ratio)
                pg_loss1 = -batch["advantages"] * ratio
                pg_loss2 = -batch["advantages"] * torch.clamp(
                    ratio, 1.0 - self.clip_coef, 1.0 + self.clip_coef
                )
                policy_loss = torch.max(pg_loss1, pg_loss2).mean()

                value_loss = 0.5 * ((values - batch["returns"]) ** 2).mean()
                entropy_loss = entropy.mean()

                loss = (
                    policy_loss
                    - self.ent_coef * entropy_loss
                    + self.vf_coef * value_loss
                )

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    self.policy.parameters(), self.max_grad_norm
                )
                self.optimizer.step()

                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                    clip_fraction = (
                        (torch.abs(ratio - 1.0) > self.clip_coef)
                        .float()
                        .mean()
                        .item()
                    )

                policy_losses.append(policy_loss.item())
                value_losses.append(value_loss.item())
                entropies.append(entropy_loss.item())
                approx_kls.append(approx_kl)
                clip_fractions.append(clip_fraction)

        return PPOStats(
            policy_loss=float(np.mean(policy_losses)),
            value_loss=float(np.mean(value_losses)),
            entropy=float(np.mean(entropies)),
            approx_kl=float(np.mean(approx_kls)),
            clip_fraction=float(np.mean(clip_fractions)),
        )

    @staticmethod
    def collect_transition(
        policy: ActorCritic,
        obs: dict,
        reward: float,
        done: bool,
    ) -> Transition:
        with torch.no_grad():
            out = policy.act(obs)
        return Transition(
            viewcone=obs["viewcone"],
            features=obs["features"],
            action_mask=obs["action_mask"],
            action=out.action,
            log_prob=float(out.log_prob.item()),
            value=float(out.value.item()),
            reward=float(reward),
            done=float(done),
        )
