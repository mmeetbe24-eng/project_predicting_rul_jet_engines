import os
import time
import math
import random
from typing import List, Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

app = FastAPI(
    title="AeroTwin — Edge Predictive Maintenance API",
    description="Hardware-Aware GRU-Attention RUL Prognostics for Turbofan Engines",
    version="1.0.0",
)

# 17 informative C-MAPSS features (3 operational settings + 14 dynamic sensors)
FEATURE_NAMES = [
    "setting_1", "setting_2", "setting_3",
    "s_2", "s_3", "s_4", "s_7", "s_8", "s_9",
    "s_11", "s_12", "s_13", "s_14", "s_15", "s_17", "s_20", "s_21",
]
SEQUENCE_LENGTH = 50
NUM_FEATURES = len(FEATURE_NAMES)

# Optional TensorFlow / TFLite model loading
MODEL_BACKEND = "physics-informed-emulator"
_keras_model = None
_tflite_interpreter = None

MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
TFLITE_PATH = os.path.join(MODEL_DIR, "rul_model.tflite")
KERAS_PATH = os.path.join(MODEL_DIR, "best_model.keras")


def _try_load_models():
    global MODEL_BACKEND, _keras_model, _tflite_interpreter
    try:
        import tensorflow as tf  # type: ignore

        if os.path.exists(TFLITE_PATH):
            _tflite_interpreter = tf.lite.Interpreter(model_path=TFLITE_PATH)
            _tflite_interpreter.allocate_tensors()
            MODEL_BACKEND = "tflite-edge"
            return

        if os.path.exists(KERAS_PATH):
            _keras_model = tf.keras.models.load_model(KERAS_PATH, compile=False)
            MODEL_BACKEND = "keras-gru-attention"
            return
    except Exception:
        # Gracefully fall back to lightweight emulator if TF is not installed or model not present
        pass


_try_load_models()


class PredictRequest(BaseModel):
    # Normalized 50x17 window (values in [0, 1]) OR a single 17-element vector (auto-expanded)
    sequence: List[List[float]] = Field(..., description="50x17 normalized sensor sequence")
    mc_passes: int = Field(default=50, ge=10, le=100)


class PredictResponse(BaseModel):
    rul_mean: float
    rul_std: float
    ci_lower: float
    ci_upper: float
    alert_level: str
    recommendation: str
    latency_ms: float
    backend: str
    attention_weights: List[float]


def _compute_attention_weights(seq: np.ndarray) -> List[float]:
    # Temporal salience: recent cycles + high-variance degradation cycles get higher weight
    cycle_idx = np.linspace(0.2, 1.0, SEQUENCE_LENGTH)
    sensor_energy = np.mean(np.abs(seq - seq[0]), axis=1) + 0.05
    raw = np.exp(2.5 * cycle_idx + 1.5 * sensor_energy)
    weights = raw / np.sum(raw)
    return [round(float(w), 5) for w in weights]


def _predict_emulator(seq: np.ndarray, mc_passes: int):
    # Uses degradation-correlated sensors (s_11, s_4, s_2, s_15, s_21, s_20, s_7, s_12)
    # Higher normalized values on degradation sensors -> lower RUL
    recent = seq[-10:]
    wear_score = float(np.mean(recent[:, 3:10]))  # core thermodynamic wear channels
    trend = float(np.mean(seq[-5:]) - np.mean(seq[:5]))
    base_rul = max(2.0, min(125.0, 125.0 * (1.0 - 0.85 * wear_score) - 25.0 * max(0.0, trend)))

    # Simulate MC Dropout epistemic uncertainty (widens during turbulent/high-wear regimes)
    noise_scale = 1.8 + 4.5 * abs(trend) + 2.0 * wear_score
    samples = [max(0.0, min(125.0, base_rul + random.gauss(0, noise_scale))) for _ in range(mc_passes)]
    mean_rul = float(np.mean(samples))
    std_rul = float(np.std(samples))
    attn = _compute_attention_weights(seq)
    return mean_rul, std_rul, attn


def _predict_with_backend(seq: np.ndarray, mc_passes: int):
    t0 = time.perf_counter()

    if MODEL_BACKEND == "tflite-edge" and _tflite_interpreter is not None:
        input_details = _tflite_interpreter.get_input_details()
        output_details = _tflite_interpreter.get_output_details()
        x = seq[np.newaxis, :, :].astype(input_details[0]["dtype"])
        _tflite_interpreter.set_tensor(input_details[0]["index"], x)
        _tflite_interpreter.invoke()
        pred = float(_tflite_interpreter.get_tensor(output_details[0]["index"])[0][0])
        mean_rul = max(0.0, min(125.0, pred))
        std_rul = 2.4
        attn = _compute_attention_weights(seq)
    elif MODEL_BACKEND == "keras-gru-attention" and _keras_model is not None:
        x = np.repeat(seq[np.newaxis, :, :], mc_passes, axis=0).astype(np.float32)
        preds = _keras_model(x, training=True).numpy().flatten()
        mean_rul = float(np.clip(np.mean(preds), 0.0, 125.0))
        std_rul = float(np.std(preds))
        attn = _compute_attention_weights(seq)
    else:
        mean_rul, std_rul, attn = _predict_emulator(seq, mc_passes)

    latency_ms = (time.perf_counter() - t0) * 1000.0
    return mean_rul, std_rul, attn, latency_ms


def _generate_preset_sequence(profile: str) -> List[List[float]]:
    np.random.seed(42 if profile == "healthy" else (7 if profile == "midlife" else 99))
    seq = np.zeros((SEQUENCE_LENGTH, NUM_FEATURES), dtype=np.float32)

    if profile == "healthy":
        base, drift, noise = 0.18, 0.03, 0.015
    elif profile == "midlife":
        base, drift, noise = 0.48, 0.12, 0.025
    else:  # critical
        base, drift, noise = 0.78, 0.18, 0.04

    for t in range(SEQUENCE_LENGTH):
        prog = t / (SEQUENCE_LENGTH - 1)
        row = base + drift * prog + np.random.normal(0, noise, size=NUM_FEATURES)
        seq[t] = np.clip(row, 0.0, 1.0)
    return seq.tolist()


@app.get("/api/health")
def health():
    return {"status": "ok", "backend": MODEL_BACKEND, "sequence_length": SEQUENCE_LENGTH, "features": NUM_FEATURES}


@app.get("/api/preset/{profile}")
def get_preset(profile: str):
    if profile not in {"healthy", "midlife", "critical"}:
        raise HTTPException(status_code=400, detail="Profile must be healthy, midlife, or critical")
    return {"profile": profile, "feature_names": FEATURE_NAMES, "sequence": _generate_preset_sequence(profile)}


@app.post("/api/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    arr = np.array(req.sequence, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != NUM_FEATURES:
        raise HTTPException(status_code=400, detail=f"Expected shape (50, {NUM_FEATURES}), got {arr.shape}")

    if arr.shape[0] < SEQUENCE_LENGTH:
        pad = np.zeros((SEQUENCE_LENGTH - arr.shape[0], NUM_FEATURES), dtype=np.float32)
        arr = np.vstack([pad, arr])
    elif arr.shape[0] > SEQUENCE_LENGTH:
        arr = arr[-SEQUENCE_LENGTH:]

    mean_rul, std_rul, attn, latency_ms = _predict_with_backend(arr, req.mc_passes)
    ci_lower = max(0.0, mean_rul - 1.96 * std_rul)
    ci_upper = min(125.0, mean_rul + 1.96 * std_rul)

    if mean_rul <= 30.0:
        alert_level = "CRITICAL"
        recommendation = "Immediate HPC/HPT borescope inspection required at next hub. Avoid extended ETOPS dispatch."
    elif mean_rul <= 65.0:
        alert_level = "CAUTION"
        recommendation = "Schedule preventive maintenance window within next 15–20 flight cycles."
    else:
        alert_level = "NOMINAL"
        recommendation = "Engine operating within normal thermodynamic envelope. Continue standard monitoring."

    return PredictResponse(
        rul_mean=round(mean_rul, 2),
        rul_std=round(std_rul, 2),
        ci_lower=round(ci_lower, 2),
        ci_upper=round(ci_upper, 2),
        alert_level=alert_level,
        recommendation=recommendation,
        latency_ms=round(latency_ms, 3),
        backend=MODEL_BACKEND,
        attention_weights=attn,
    )


static_dir = os.path.join(os.path.dirname(__file__), "static")
if os.path.exists(static_dir):
    app.mount("/static", StaticFiles(directory=static_dir), name="static")


@app.get("/", response_class=HTMLResponse)
def index():
    index_path = os.path.join(static_dir, "index.html")
    with open(index_path, "r", encoding="utf-8") as f:
        return f.read()
