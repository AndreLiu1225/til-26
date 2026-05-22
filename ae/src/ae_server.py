"""Runs the AE server."""

from __future__ import annotations

import json

from ae_manager import AEManager
from fastapi import FastAPI, Request

app = FastAPI()
manager = AEManager()


@app.post("/ae")
async def ae(request: Request) -> dict[str, list[dict[str, int]]]:
    """Feed observations into the AE model and return actions."""
    body = await request.body()
    if not body.strip():
        manager.reset()
        return {"predictions": []}

    input_json = json.loads(body)
    predictions = []
    for instance in input_json["instances"]:
        observation = instance["observation"]
        # reset environment on a new round
        # You will have to do your own internal counting and reset your own system between rounds!
        # if observation["step"] == 0:
            # do internal resetting here
        predictions.append({"action": manager.ae(observation)})
    return {"predictions": predictions}


@app.get("/health")
def health() -> dict[str, str]:
    """Health check endpoint."""
    return {"message": "health ok"}
