#!/usr/bin/env python3
"""
Evaluate a trained checkpoint in the parallel Bomberman environment.

Example:
    uv run python -m training.eval --checkpoint training/checkpoints/policy_final.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from training.env import make_parallel_train_env
from training.networks import ActorCritic
from training.utils import load_checkpoint, set_seed


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained policy")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-teams", type=int, default=None)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--training-config", type=Path, default=Path("training/config.yaml"))
    parser.add_argument("--env-config", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    set_seed(args.seed)
    device = torch.device(args.device)

    env_overrides = {}
    if args.num_teams is not None:
        env_overrides["num_teams"] = args.num_teams

    env = make_parallel_train_env(
        args.training_config,
        args.env_config,
        env_overrides or None,
    )

    payload = torch.load(args.checkpoint, map_location=device, weights_only=False)
    viewcone_shape = tuple(payload["viewcone_shape"])
    feature_dim = int(payload["feature_dim"])

    policy = ActorCritic(viewcone_shape, feature_dim).to(device)
    load_checkpoint(args.checkpoint, policy=policy, device=device)
    policy.eval()

    returns: list[float] = []
    for ep in range(args.episodes):
        obs, _ = env.reset(seed=args.seed + ep)
        ep_return = {a: 0.0 for a in env.possible_agents}

        while env.agents:
            actions = {}
            for agent in env.agents:
                if agent not in obs:
                    continue
                out = policy.act(obs[agent], deterministic=True)
                actions[agent] = out.action
            obs, rewards, terminations, truncations, _ = env.step(actions)
            for agent, reward in rewards.items():
                ep_return[agent] = ep_return.get(agent, 0.0) + float(reward)
            if any(terminations.values()) or any(truncations.values()):
                break

        mean_ret = float(np.mean(list(ep_return.values())))
        returns.append(mean_ret)
        print(f"episode={ep + 1} mean_return={mean_ret:.2f} per_agent={ep_return}")

    env.close()
    print(f"mean_return over {args.episodes} episodes: {np.mean(returns):.2f}")


if __name__ == "__main__":
    main()
