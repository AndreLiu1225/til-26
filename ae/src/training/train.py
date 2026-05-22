#!/usr/bin/env python3
"""
Train a shared PPO policy on the TIL Bomberman PettingZoo environment.

Example:
    uv sync --group training
    uv run python -m training.train --num-teams 2 --total-timesteps 100000
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from training.buffer import RolloutBuffer, Transition
from training.env import load_training_config, make_parallel_train_env
from training.networks import ActorCritic
from training.ppo import PPOTrainer
from training.utils import save_checkpoint, set_seed, write_metrics


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train PPO on TIL Bomberman")
    parser.add_argument(
        "--training-config",
        type=Path,
        default=Path("training/config.yaml"),
    )
    parser.add_argument(
        "--env-config",
        type=Path,
        default=None,
        help="Optional til_environment YAML (defaults to structured defaults)",
    )
    parser.add_argument("--num-teams", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--total-timesteps", type=int, default=None)
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    return parser.parse_args()


def _resolve_device(name: str) -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


def _episode_done(terminations: dict, truncations: dict) -> bool:
    return any(terminations.values()) or any(truncations.values())


def main() -> None:
    args = _parse_args()
    env_overrides = {}
    if args.num_teams is not None:
        env_overrides["num_teams"] = args.num_teams

    env_cfg, train_cfg = load_training_config(
        args.training_config,
        args.env_config,
        env_overrides or None,
    )
    if args.total_timesteps is not None:
        train_cfg.ppo.total_timesteps = args.total_timesteps

    set_seed(args.seed)
    device = _resolve_device(args.device)

    env = make_parallel_train_env(
        args.training_config,
        args.env_config,
        env_overrides or None,
    )

    sample_agent = env.possible_agents[0]
    sample_obs, _ = env.reset(seed=args.seed)
    obs0 = sample_obs[sample_agent]
    viewcone_shape = tuple(obs0["viewcone"].shape)
    feature_dim = int(obs0["features"].shape[0])

    policy = ActorCritic(
        viewcone_shape,
        feature_dim,
        conv_channels=list(train_cfg.policy.conv_channels),
        hidden_size=int(train_cfg.policy.hidden_size),
    ).to(device)

    trainer = PPOTrainer(
        policy,
        learning_rate=float(train_cfg.ppo.learning_rate),
        gamma=float(train_cfg.ppo.gamma),
        gae_lambda=float(train_cfg.ppo.gae_lambda),
        clip_coef=float(train_cfg.ppo.clip_coef),
        ent_coef=float(train_cfg.ppo.ent_coef),
        vf_coef=float(train_cfg.ppo.vf_coef),
        max_grad_norm=float(train_cfg.ppo.max_grad_norm),
        update_epochs=int(train_cfg.ppo.update_epochs),
        minibatch_size=int(train_cfg.ppo.minibatch_size),
        device=device,
    )

    checkpoint_dir = Path(
        args.checkpoint_dir or train_cfg.logging.checkpoint_dir
    )
    metrics_path = Path(train_cfg.logging.run_dir) / "metrics.jsonl"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    total_timesteps = int(train_cfg.ppo.total_timesteps)
    rollout_steps = int(train_cfg.ppo.rollout_steps)
    global_step = 0
    update_idx = 0

    print(
        f"Training on {device} | teams={env_cfg.env.num_teams} "
        f"| viewcone={viewcone_shape} | target_steps={total_timesteps}"
    )

    while global_step < total_timesteps:
        buffer = RolloutBuffer()
        obs, _ = env.reset(seed=args.seed + update_idx)
        episode_returns: dict[str, float] = {a: 0.0 for a in env.possible_agents}
        episode_count = 0

        while len(buffer) < rollout_steps and global_step < total_timesteps:
            if not env.agents:
                obs, _ = env.reset(seed=args.seed + update_idx + episode_count)
                episode_count += 1
                episode_returns = {a: 0.0 for a in env.possible_agents}

            actions = {}
            acting_agents: list[str] = []
            action_outputs = {}
            for agent in env.agents:
                if agent not in obs:
                    continue
                out = policy.act(obs[agent])
                actions[agent] = out.action
                acting_agents.append(agent)
                action_outputs[agent] = out

            next_obs, rewards, terminations, truncations, _ = env.step(actions)

            done = _episode_done(terminations, truncations)
            for agent in acting_agents:
                out = action_outputs[agent]
                agent_obs = obs[agent]
                buffer.add(
                    Transition(
                        viewcone=agent_obs["viewcone"],
                        features=agent_obs["features"],
                        action_mask=agent_obs["action_mask"],
                        action=out.action,
                        log_prob=float(out.log_prob.item()),
                        value=float(out.value.item()),
                        reward=float(rewards.get(agent, 0.0)),
                        done=float(done),
                    )
                )
                episode_returns[agent] = episode_returns.get(agent, 0.0) + float(
                    rewards.get(agent, 0.0)
                )
                global_step += 1

            obs = next_obs
            if done:
                episode_count += 1
                obs, _ = env.reset(seed=args.seed + update_idx + episode_count)
                episode_returns = {a: 0.0 for a in env.possible_agents}

        if len(buffer) == 0:
            break

        lr = float(train_cfg.ppo.learning_rate)
        if bool(train_cfg.ppo.anneal_lr):
            progress = global_step / max(1, total_timesteps)
            lr = lr * (1.0 - progress)

        stats = trainer.update(buffer, learning_rate=lr)
        update_idx += 1

        mean_return = float(np.mean(list(episode_returns.values()) or [0.0]))
        metrics = {
            "update": update_idx,
            "global_step": global_step,
            "buffer_size": len(buffer),
            "mean_episode_return": mean_return,
            "learning_rate": lr,
            **stats.__dict__,
        }
        write_metrics(metrics_path, metrics)

        if update_idx % int(train_cfg.logging.log_interval) == 0:
            print(
                f"update={update_idx:04d} step={global_step} "
                f"return={mean_return:.2f} "
                f"pi={stats.policy_loss:.3f} vf={stats.value_loss:.3f} "
                f"ent={stats.entropy:.3f} kl={stats.approx_kl:.4f}"
            )

        if update_idx % int(train_cfg.logging.save_interval) == 0:
            ckpt = checkpoint_dir / f"policy_update_{update_idx:04d}.pt"
            save_checkpoint(
                ckpt,
                policy=policy,
                optimizer=trainer.optimizer,
                update=update_idx,
                global_step=global_step,
                viewcone_shape=viewcone_shape,
                feature_dim=feature_dim,
                extra={"env_cfg": dict(env_cfg.env)},
            )

    final_ckpt = checkpoint_dir / "policy_final.pt"
    save_checkpoint(
        final_ckpt,
        policy=policy,
        optimizer=trainer.optimizer,
        update=update_idx,
        global_step=global_step,
        viewcone_shape=viewcone_shape,
        feature_dim=feature_dim,
        extra={"env_cfg": dict(env_cfg.env)},
    )
    env.close()
    print(f"Finished training. Final checkpoint: {final_ckpt}")


if __name__ == "__main__":
    main()
