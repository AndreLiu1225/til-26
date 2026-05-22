"""On-policy rollout storage for PPO."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class Transition:
    viewcone: np.ndarray
    features: np.ndarray
    action_mask: np.ndarray
    action: int
    log_prob: float
    value: float
    reward: float
    done: float


class RolloutBuffer:
    def __init__(self) -> None:
        self.transitions: list[Transition] = []

    def __len__(self) -> int:
        return len(self.transitions)

    def clear(self) -> None:
        self.transitions.clear()

    def add(self, transition: Transition) -> None:
        self.transitions.append(transition)

    def compute_gae(
        self,
        *,
        gamma: float,
        gae_lambda: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        rewards = np.array([t.reward for t in self.transitions], dtype=np.float32)
        values = np.array([t.value for t in self.transitions], dtype=np.float32)
        dones = np.array([t.done for t in self.transitions], dtype=np.float32)

        advantages = np.zeros_like(rewards)
        last_gae = 0.0
        next_value = 0.0
        for step in reversed(range(len(rewards))):
            if step == len(rewards) - 1:
                next_non_terminal = 1.0 - dones[step]
                next_val = next_value
            else:
                next_non_terminal = 1.0 - dones[step]
                next_val = values[step + 1]
            delta = (
                rewards[step]
                + gamma * next_val * next_non_terminal
                - values[step]
            )
            last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
            advantages[step] = last_gae
        returns = advantages + values
        return advantages, returns

    def minibatches(
        self,
        batch_size: int,
        advantages: np.ndarray,
        returns: np.ndarray,
        *,
        device: torch.device,
    ):
        n = len(self.transitions)
        indices = np.arange(n)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        viewcones = np.stack([t.viewcone for t in self.transitions])
        features = np.stack([t.features for t in self.transitions])
        masks = np.stack([t.action_mask for t in self.transitions])
        actions = np.array([t.action for t in self.transitions], dtype=np.int64)
        old_log_probs = np.array(
            [t.log_prob for t in self.transitions], dtype=np.float32
        )

        for start in range(0, n, batch_size):
            idx = indices[start : start + batch_size]
            yield {
                "viewcone": torch.as_tensor(
                    viewcones[idx], dtype=torch.float32, device=device
                ),
                "features": torch.as_tensor(
                    features[idx], dtype=torch.float32, device=device
                ),
                "action_mask": torch.as_tensor(
                    masks[idx], dtype=torch.float32, device=device
                ),
                "actions": torch.as_tensor(
                    actions[idx], dtype=torch.long, device=device
                ),
                "old_log_probs": torch.as_tensor(
                    old_log_probs[idx], dtype=torch.float32, device=device
                ),
                "advantages": torch.as_tensor(
                    advantages[idx], dtype=torch.float32, device=device
                ),
                "returns": torch.as_tensor(
                    returns[idx], dtype=torch.float32, device=device
                ),
            }
