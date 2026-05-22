"""Manages the AE model."""

from __future__ import annotations

import os
from pathlib import Path

import torch

from training.config_loader import load_inference_config
from training.networks import ActorCritic
from training.obs_transform import ObservationTransformer

_TRAINING_CONFIG = Path(__file__).resolve().parent / "training" / "config.yaml"
_DEFAULT_CHECKPOINT = (
    Path(__file__).resolve().parent.parent / "checkpoints" / "policy_final.pt"
)


class AEManager:

    def __init__(self) -> None:
        env_cfg, train_cfg = load_inference_config(_TRAINING_CONFIG)

        checkpoint_path = Path(
            os.environ.get("AE_CHECKPOINT", str(_DEFAULT_CHECKPOINT))
        )
        device = torch.device(os.environ.get("AE_DEVICE", "cpu"))

        payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
        self._policy = ActorCritic(
            tuple(payload["viewcone_shape"]),
            int(payload["feature_dim"]),
            conv_channels=list(train_cfg.policy.conv_channels),
            hidden_size=int(train_cfg.policy.hidden_size),
        ).to(device)
        self._policy.load_state_dict(payload["policy_state"])
        self._policy.eval()

        self._transformer = ObservationTransformer(
            env_cfg, frame_stack=int(train_cfg.policy.frame_stack)
        )

    def reset(self) -> None:
        """Reset per-episode state (frame stacks)."""
        self._transformer.reset()

    def ae(self, observation: dict[str, int | list[int] | list[list]]) -> int:
        """Return the next action for the agent given a raw environment observation."""
        step = observation.get("step", -1)
        if step == 0 or step == "0":
            self.reset()

        policy_obs = self._transformer.transform(observation)
        return self._policy.act(policy_obs, deterministic=True).action
