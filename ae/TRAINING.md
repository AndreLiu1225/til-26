# AE training and submission

All model code, checkpoints, and the competition server live under `ae/`. The `til-26-ae` submodule is only the game environment (`til_environment`).

## Setup (local)

```bash
cd ae
/opt/homebrew/bin/python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
```

From `ae/src` (so `training` imports resolve):

```bash
cd ae/src
```

## Train

```bash
python -m training.train --num-teams 2 --total-timesteps 100000
```

Competition-shaped config:

```bash
python -m training.train \
  --env-config ../../til-26-ae/til_environment/bomberman_config.yaml \
  --num-teams 6
```

Checkpoints: `ae/checkpoints/` · Metrics: `ae/runs/metrics.jsonl`

## Evaluate

```bash
python -m training.eval --checkpoint ../checkpoints/policy_final.pt --episodes 10
```

## Test locally (competition harness)

**Terminal 1** (use the `ae` venv — not Anaconda’s global `uvicorn`):

```bash
cd ae
source .venv/bin/activate
pip install -r requirements.txt

cd src
uvicorn ae_server:app --port 5005 --host 127.0.0.1
```

**Terminal 2** (repo root):

```bash
python test/test_ae.py
```

## Submit (GCP Workbench)

```bash
til build ae
til test ae
til submit ae
```
