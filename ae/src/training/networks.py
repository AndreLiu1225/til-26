"""Actor-critic network with masked discrete actions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from til_environment.actions import NUM_ACTIONS_V2


@dataclass(frozen=True)
class PolicyOutput:
    action: int
    log_prob: torch.Tensor
    entropy: torch.Tensor
    value: torch.Tensor


def _masked_logits(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    masked = logits.clone()
    masked = masked.masked_fill(mask < 0.5, -1e8)
    return masked


class ActorCritic(nn.Module):
    """CNN over viewcone + MLP over scalars; shared trunk for actor and critic."""

    def __init__(
        self,
        viewcone_shape: tuple[int, int, int],
        feature_dim: int,
        *,
        conv_channels: list[int] | None = None,
        hidden_size: int = 256,
    ) -> None:
        super().__init__()
        conv_channels = conv_channels or [32, 64, 64]
        _, _, c = viewcone_shape
        layers: list[nn.Module] = []
        in_ch = c
        for out_ch in conv_channels:
            layers.extend(
                [
                    nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
                    nn.ReLU(),
                ]
            )
            in_ch = out_ch
        layers.append(nn.AdaptiveAvgPool2d((1, 1)))
        self.conv = nn.Sequential(*layers)
        conv_flat = in_ch
        self.trunk = nn.Sequential(
            nn.Linear(conv_flat + feature_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
        )
        self.actor = nn.Linear(hidden_size, NUM_ACTIONS_V2)
        self.critic = nn.Linear(hidden_size, 1)

    def _encode(
        self,
        viewcone: torch.Tensor,
        features: torch.Tensor,
    ) -> torch.Tensor:
        # viewcone: (B, H, W, C) -> (B, C, H, W)
        x = viewcone.permute(0, 3, 1, 2)
        x = self.conv(x)
        x = torch.flatten(x, start_dim=1)
        return self.trunk(torch.cat([x, features], dim=-1))

    def forward(
        self,
        obs: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self._encode(obs["viewcone"], obs["features"])
        return self.actor(hidden), self.critic(hidden).squeeze(-1)

    @torch.no_grad()
    def act(
        self,
        obs: dict[str, np.ndarray],
        *,
        deterministic: bool = False,
    ) -> PolicyOutput:
        tensor_obs = {
            "viewcone": torch.as_tensor(
                obs["viewcone"], dtype=torch.float32, device=self._device()
            ).unsqueeze(0),
            "features": torch.as_tensor(
                obs["features"], dtype=torch.float32, device=self._device()
            ).unsqueeze(0),
            "action_mask": torch.as_tensor(
                obs["action_mask"], dtype=torch.float32, device=self._device()
            ).unsqueeze(0),
        }
        logits, value = self.forward(tensor_obs)
        logits = _masked_logits(logits, tensor_obs["action_mask"])
        dist = Categorical(logits=logits)
        if deterministic:
            action = int(torch.argmax(logits, dim=-1).item())
        else:
            action = int(dist.sample().item())
        log_prob = dist.log_prob(torch.tensor(action, device=self._device()))
        return PolicyOutput(
            action=action,
            log_prob=log_prob,
            entropy=dist.entropy(),
            value=value.squeeze(0),
        )

    def evaluate_batch(
        self,
        obs: dict[str, torch.Tensor],
        actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, values = self.forward(obs)
        logits = _masked_logits(logits, obs["action_mask"])
        dist = Categorical(logits=logits)
        log_probs = dist.log_prob(actions)
        entropy = dist.entropy()
        return log_probs, entropy, values

    def _device(self) -> torch.device:
        return next(self.parameters()).device
