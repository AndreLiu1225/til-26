"""Training helpers: seeding, checkpoints, logging."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

from training.networks import ActorCritic


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def save_checkpoint(
    path: Path,
    *,
    policy: ActorCritic,
    optimizer: torch.optim.Optimizer,
    update: int,
    global_step: int,
    viewcone_shape: tuple[int, int, int],
    feature_dim: int,
    extra: dict[str, Any] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "policy_state": policy.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "update": update,
        "global_step": global_step,
        "viewcone_shape": viewcone_shape,
        "feature_dim": feature_dim,
        "extra": extra or {},
    }
    torch.save(payload, path)


def load_checkpoint(
    path: Path,
    *,
    policy: ActorCritic,
    optimizer: torch.optim.Optimizer | None = None,
    device: torch.device,
) -> dict[str, Any]:
    payload = torch.load(path, map_location=device, weights_only=False)
    policy.load_state_dict(payload["policy_state"])
    if optimizer is not None and "optimizer_state" in payload:
        optimizer.load_state_dict(payload["optimizer_state"])
    return payload


def write_metrics(path: Path, metrics: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(metrics) + "\n")
