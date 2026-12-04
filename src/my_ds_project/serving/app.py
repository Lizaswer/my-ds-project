"""HTTP facade for Triton."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import tritonclient.http as httpclient
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

TRITON_URL = os.getenv("TRITON_URL", "triton:8000")
MODEL_NAME = os.getenv("MODEL_NAME", "cifar_cnn")
MODEL_VERSION = os.getenv("MODEL_VERSION", "1")
STATS_PATH = Path(os.getenv("STATS_PATH", "/app/data/processed/v1/stats.json"))
CLASS_NAMES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]
try:
    stats = json.loads(STATS_PATH.read_text())
    MEAN = np.asarray(stats["mean"], dtype=np.float32)
    STD = np.asarray(stats["std"], dtype=np.float32)
except Exception:
    MEAN = np.zeros(3, dtype=np.float32)
    STD = np.ones(3, dtype=np.float32)
client = httpclient.InferenceServerClient(url=TRITON_URL)
app = FastAPI(title="CIFAR prediction service")


def ready() -> bool:
    try:
        return bool(client.is_server_ready() and client.is_model_ready(MODEL_NAME, MODEL_VERSION))
    except Exception:
        return False


def preprocess(data: bytes) -> np.ndarray:
    try:
        image = Image.open(io.BytesIO(data)).convert("RGB").resize((32, 32))
    except (UnidentifiedImageError, OSError) as e:
        raise HTTPException(415, "File is not a valid PNG or JPEG image") from e
    arr = np.asarray(image, dtype=np.float32) / 255.0
    return ((arr - MEAN) / STD).transpose(2, 0, 1)[None, ...].astype(np.float32)


@app.get("/health")
async def health() -> dict[str, str]:
    if not ready():
        raise HTTPException(503, "Triton or model is not ready")
    return {"status": "ok"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> dict[str, Any]:  # noqa: B008
    data = await file.read()
    if not data:
        raise HTTPException(400, "Image file is empty")
    if not ready():
        raise HTTPException(503, "Triton or model is not ready")
    inp = preprocess(data)
    request = httpclient.InferInput("input", inp.shape, "FP32")
    request.set_data_from_numpy(inp)
    try:
        result = client.infer(MODEL_NAME, [request], model_version=MODEL_VERSION)
        logits = result.as_numpy("logits")[0]
    except Exception as e:
        raise HTTPException(502, "Triton inference failed") from e
    probs = np.exp(logits - np.max(logits))
    probs = (probs / probs.sum()).tolist()
    idx = int(np.argmax(probs))
    return {
        "class_id": idx,
        "class_name": CLASS_NAMES[idx],
        "probabilities": probs,
        "model_name": MODEL_NAME,
        "model_version": MODEL_VERSION,
    }
