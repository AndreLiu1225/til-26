#!/usr/bin/env python3
"""
Serve a trained checkpoint for the TIL AE HTTP test harness (localhost:5005/ae).

Terminal 1 — start the model server:
    uv run python -m training.serve --checkpoint training/checkpoints/policy_final.pt

Terminal 2 — run your AE test script (posts observations to /ae).

Empty POST body  -> reset frame-stack state (call once per env.reset()).
JSON POST body   -> {"instances": [{"observation": <raw env dict>}]}
                -> {"predictions": [{"action": <int>}]}
"""

from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import torch

from training.env import load_training_config
from training.networks import ActorCritic
from training.obs_transform import ObservationTransformer
from training.utils import load_checkpoint


class InferenceServer(HTTPServer):
    allow_reuse_address = True

    policy: ActorCritic
    transformer: ObservationTransformer
    device: torch.device


class AEHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:  # noqa: A003
        return

    def do_POST(self) -> None:  # noqa: N802
        if self.path.rstrip("/") != "/ae":
            self.send_error(404)
            return

        srv: InferenceServer = self.server  # type: ignore[assignment]
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length) if length else b""

        if not body.strip():
            srv.transformer.reset()
            self._respond({"predictions": []})
            return

        payload = json.loads(body.decode("utf-8"))
        predictions = []
        for item in payload.get("instances", []):
            policy_obs = srv.transformer.transform(item["observation"])
            out = srv.policy.act(policy_obs, deterministic=True)
            predictions.append({"action": int(out.action)})

        self._respond({"predictions": predictions})

    def _respond(self, payload: dict) -> None:
        data = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve policy for AE HTTP tests")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5005)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--training-config", type=Path, default=Path("training/config.yaml"))
    parser.add_argument("--env-config", type=Path, default=None)
    args = parser.parse_args()

    env_cfg, train_cfg = load_training_config(args.training_config, args.env_config)
    device = torch.device(args.device)

    payload = torch.load(args.checkpoint, map_location=device, weights_only=False)
    policy = ActorCritic(
        tuple(payload["viewcone_shape"]),
        int(payload["feature_dim"]),
        conv_channels=list(train_cfg.policy.conv_channels),
        hidden_size=int(train_cfg.policy.hidden_size),
    ).to(device)
    load_checkpoint(args.checkpoint, policy=policy, device=device)
    policy.eval()

    try:
        httpd = InferenceServer((args.host, args.port), AEHandler)
    except OSError as exc:
        raise SystemExit(
            f"Could not bind to {args.host}:{args.port} ({exc}). "
            "Another process may already be using this port — "
            f"try `lsof -i :{args.port}` or pass `--port`."
        ) from exc
    httpd.policy = policy
    httpd.transformer = ObservationTransformer(
        env_cfg, frame_stack=int(train_cfg.policy.frame_stack)
    )
    httpd.device = device

    print(f"Serving {args.checkpoint} at http://{args.host}:{args.port}/ae")
    httpd.serve_forever()


if __name__ == "__main__":
    main()
