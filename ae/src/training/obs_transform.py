"""Convert raw Bomberman dict observations into policy inputs."""

from __future__ import annotations

from collections import deque

import numpy as np

from til_environment.config import DictConfig


class ObservationTransformer:
    """Stateful viewcone frame-stacking (must reset each episode)."""

    def __init__(self, env_cfg: DictConfig, *, frame_stack: int = 4) -> None:
        self.frame_stack = max(1, int(frame_stack))
        self.grid_size = int(env_cfg.env.grid_size)
        self.max_health = float(env_cfg.entities.agent.max_health)
        self.max_base_health = float(env_cfg.entities.base.max_health)
        self.max_resources = float(env_cfg.resources.max_team_resources)
        self.max_bombs = int(env_cfg.resources.max_team_bombs)
        self.num_iters = int(env_cfg.env.num_iters)
        self.freeze_turns = int(env_cfg.entities.agent.freeze_turns)
        self._viewcone_stacks: dict[str, deque[np.ndarray]] = {}

    def reset(self) -> None:
        self._viewcone_stacks = {}

    def transform(self, raw: dict, agent_id: str = "agent_0") -> dict:
        """Accept env dict obs (numpy arrays or JSON lists)."""
        agent_vc = np.asarray(raw["agent_viewcone"], dtype=np.float32)
        base_vc = np.asarray(raw["base_viewcone"], dtype=np.float32)
        viewcone = np.concatenate([agent_vc, base_vc], axis=1)

        if self.frame_stack > 1:
            stack = self._viewcone_stacks.setdefault(
                agent_id, deque(maxlen=self.frame_stack)
            )
            stack.append(viewcone)
            while len(stack) < self.frame_stack:
                stack.appendleft(viewcone.copy())
            viewcone = np.concatenate(list(stack), axis=-1)

        def _scalar(key: str, index: int | None = None) -> float:
            value = raw[key]
            if index is not None:
                value = value[index]
            return float(value)

        features = np.array(
            [
                _scalar("direction") / 3.0,
                _scalar("location", 0) / self.grid_size,
                _scalar("location", 1) / self.grid_size,
                _scalar("base_location", 0) / self.grid_size,
                _scalar("base_location", 1) / self.grid_size,
                _scalar("health", 0) / self.max_health,
                _scalar("frozen_ticks") / max(1, self.freeze_turns),
                _scalar("base_health", 0) / self.max_base_health,
                _scalar("team_resources", 0) / self.max_resources,
                _scalar("team_bombs") / max(1, self.max_bombs),
                _scalar("step") / max(1, self.num_iters),
            ],
            dtype=np.float32,
        )
        action_mask = np.asarray(raw["action_mask"], dtype=np.float32)
        return {
            "viewcone": viewcone,
            "features": features,
            "action_mask": action_mask,
        }
