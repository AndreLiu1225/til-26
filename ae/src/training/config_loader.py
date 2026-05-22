"""Load configs for inference without importing til_environment."""

from __future__ import annotations

from pathlib import Path

from omegaconf import DictConfig, OmegaConf

_TRAINING_DIR = Path(__file__).resolve().parent


def load_inference_config(
    training_config_path: str | Path | None = None,
) -> tuple[DictConfig, DictConfig]:
    """Environment + training config for ae_manager / Docker (no game env deps)."""
    train_path = (
        Path(training_config_path)
        if training_config_path is not None
        else _TRAINING_DIR / "config.yaml"
    )
    train_cfg = OmegaConf.load(train_path)
    env_cfg = OmegaConf.load(_TRAINING_DIR / "inference_env.yaml")

    env_merge = OmegaConf.to_container(train_cfg.get("env", {}), resolve=True) or {}
    if env_merge:
        env_cfg = OmegaConf.merge(env_cfg, {"env": env_merge})

    return env_cfg, train_cfg
