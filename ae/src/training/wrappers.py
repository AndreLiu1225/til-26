"""Observation wrapper for policy-friendly RL training."""

from __future__ import annotations

import functools
from collections import deque

import numpy as np
from gymnasium.spaces import Box, Dict
from pettingzoo.utils.env import ActionType, AECEnv, AgentID, ObsType
from pettingzoo.utils.wrappers.base import BaseWrapper

from til_environment.actions import NUM_ACTIONS_V2


class PolicyObservationWrapper(BaseWrapper[AgentID, ObsType, ActionType]):
    """
    Convert the raw Bomberman dict observation into a fixed layout for CNN+MLP policies.

    Returns a Dict with:
      - ``viewcone``: agent + base viewcones concatenated along width (H, W_a + W_b, C)
      - ``features``: normalized scalar vector
      - ``action_mask``: legal actions (6,)
    """

    def __init__(
        self,
        env: AECEnv[AgentID, ObsType, ActionType],
        *,
        frame_stack: int = 1,
        grid_size: int = 16,
        max_health: float = 60.0,
        max_base_health: float = 100.0,
        max_resources: float = 100.0,
        max_bombs: int = 50,
        num_iters: int = 200,
        freeze_turns: int = 3,
    ) -> None:
        super().__init__(env)
        self.frame_stack = max(1, int(frame_stack))
        self.grid_size = int(grid_size)
        self.max_health = float(max_health)
        self.max_base_health = float(max_base_health)
        self.max_resources = float(max_resources)
        self.max_bombs = int(max_bombs)
        self.num_iters = int(num_iters)
        self.freeze_turns = int(freeze_turns)
        self._viewcone_stacks: dict[AgentID, deque[np.ndarray]] = {}

    def reset(self, seed=None, options=None):
        self._viewcone_stacks = {}
        return super().reset(seed, options)

    def observe(self, agent: AgentID) -> ObsType | None:
        raw = super().observe(agent)
        if raw is None:
            return None
        return self._transform(agent, raw)

    def _transform(self, agent: AgentID, raw: dict) -> dict:
        agent_vc = np.asarray(raw["agent_viewcone"], dtype=np.float32)
        base_vc = np.asarray(raw["base_viewcone"], dtype=np.float32)
        viewcone = np.concatenate([agent_vc, base_vc], axis=1)

        if self.frame_stack > 1:
            stack = self._viewcone_stacks.setdefault(
                agent, deque(maxlen=self.frame_stack)
            )
            stack.append(viewcone)
            while len(stack) < self.frame_stack:
                stack.appendleft(viewcone.copy())
            viewcone = np.concatenate(list(stack), axis=-1)

        features = np.array(
            [
                float(raw["direction"]) / 3.0,
                float(raw["location"][0]) / self.grid_size,
                float(raw["location"][1]) / self.grid_size,
                float(raw["base_location"][0]) / self.grid_size,
                float(raw["base_location"][1]) / self.grid_size,
                float(raw["health"][0]) / self.max_health,
                float(raw["frozen_ticks"]) / max(1, self.freeze_turns),
                float(raw["base_health"][0]) / self.max_base_health,
                float(raw["team_resources"][0]) / self.max_resources,
                float(raw["team_bombs"]) / max(1, self.max_bombs),
                float(raw["step"]) / max(1, self.num_iters),
            ],
            dtype=np.float32,
        )
        action_mask = np.asarray(raw["action_mask"], dtype=np.float32)
        return {
            "viewcone": viewcone,
            "features": features,
            "action_mask": action_mask,
        }

    @functools.lru_cache(maxsize=None)
    def observation_space(self, agent):
        raw_space = super().observation_space(agent)
        agent_vc = raw_space["agent_viewcone"]
        base_vc = raw_space["base_viewcone"]
        h = int(agent_vc.shape[0])
        w = int(agent_vc.shape[1]) + int(base_vc.shape[1])
        channels = int(agent_vc.shape[2]) * self.frame_stack
        return Dict(
            {
                "viewcone": Box(
                    0.0,
                    1.0,
                    shape=(h, w, channels),
                    dtype=np.float32,
                ),
                "features": Box(
                    0.0,
                    1.0,
                    shape=(11,),
                    dtype=np.float32,
                ),
                "action_mask": Box(
                    0.0,
                    1.0,
                    shape=(NUM_ACTIONS_V2,),
                    dtype=np.float32,
                ),
            }
        )
