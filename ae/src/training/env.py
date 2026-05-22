"""Environment factories for training and evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf
from pettingzoo.utils import wrappers
from pettingzoo.utils.conversions import parallel_wrapper_fn

from til_environment.bomberman_env import Bomberman
from til_environment.config import default_config, load_config

from training.wrappers import PolicyObservationWrapper

_TRAINING_DIR = Path(__file__).resolve().parent


def load_training_config(
    training_config_path: str | Path | None = None,
    env_config_path: str | Path | None = None,
    env_overrides: dict[str, Any] | None = None,
) -> tuple[DictConfig, DictConfig]:
    """Load merged environment + PPO training configs."""
    train_path = (
        Path(training_config_path)
        if training_config_path is not None
        else _TRAINING_DIR / "config.yaml"
    )
    train_cfg = OmegaConf.load(train_path)

    if env_config_path is not None:
        env_cfg = load_config(env_config_path)
    else:
        env_cfg = default_config()

    env_merge = OmegaConf.to_container(train_cfg.get("env", {}), resolve=True) or {}
    if env_overrides:
        env_merge = {**env_merge, **env_overrides}
    if env_merge:
        env_cfg = OmegaConf.merge(env_cfg, {"env": env_merge})

    return env_cfg, train_cfg


def _aec_env_factory(env_cfg: DictConfig, frame_stack: int) -> Bomberman:
    env = Bomberman(env_cfg)
    env = PolicyObservationWrapper(
        env,
        frame_stack=frame_stack,
        grid_size=int(env_cfg.env.grid_size),
        max_health=float(env_cfg.entities.agent.max_health),
        max_base_health=float(env_cfg.entities.base.max_health),
        max_resources=float(env_cfg.resources.max_team_resources),
        max_bombs=int(env_cfg.resources.max_team_bombs),
        num_iters=int(env_cfg.env.num_iters),
        freeze_turns=int(env_cfg.entities.agent.freeze_turns),
    )
    env = wrappers.AssertOutOfBoundsWrapper(env)
    env = wrappers.OrderEnforcingWrapper(env)
    return env


def make_parallel_train_env(
    training_config_path: str | Path | None = None,
    env_config_path: str | Path | None = None,
    env_overrides: dict[str, Any] | None = None,
):
    """Parallel PettingZoo env with policy-friendly observations."""
    env_cfg, train_cfg = load_training_config(
        training_config_path, env_config_path, env_overrides
    )
    frame_stack = int(train_cfg.policy.frame_stack)
    return parallel_wrapper_fn(
        lambda: _aec_env_factory(env_cfg, frame_stack)
    )()


def make_train_env(**kwargs):
    """Alias for ``make_parallel_train_env``."""
    return make_parallel_train_env(**kwargs)
