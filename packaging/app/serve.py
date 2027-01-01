"""FastAPI de prédiction des ventes avec ONNX Runtime."""

import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import yaml
from fastapi import FastAPI, HTTPException
from prometheus_client import Counter, Gauge, Histogram, make_asgi_app
from pydantic import BaseModel, ConfigDict, Field, StrictFloat, StrictInt, create_model

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

CONFIG_PATH = Path(os.getenv("DATASET_CONFIG", ROOT / "sales_dataset.yaml"))
MODEL_PATH = Path(os.getenv("MODEL_PATH", ROOT / "packaging/model/model.onnx"))
METADATA_PATH = MODEL_PATH.with_name("metadata.json")

MAX_BATCH = int(os.getenv("MAX_BATCH", "1000"))

with CONFIG_PATH.open(encoding="utf-8") as f:
    config = yaml.safe_load(f)

DATASET_NAME = config["name"]
TARGET = config["target"]["column"]
FEATURES = config["model"]["features"]

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"ONNX model not found: {MODEL_PATH}")

if not METADATA_PATH.exists():
    raise FileNotFoundError(f"Metadata not found: {METADATA_PATH}")

metadata: dict[str, Any] = json.loads(METADATA_PATH.read_text(encoding="utf-8"))

if metadata["features"] != FEATURES:
    raise ValueError("Dataset features do not match ONNX metadata.")

if metadata["problem_type"] != "regression":
    raise ValueError("This API requires a regression model.")

session = ort.InferenceSession(
    str(MODEL_PATH),
    providers=["CPUExecutionProvider"],
)

INPUT_NAME = metadata["input_name"]
OUTPUT_NAME = metadata["output_name"]

MODEL_NAME = metadata["model_name"]
MODEL_VERSION = str(metadata["model_version"])
API_VERSION = os.getenv("APP_VERSION", "1.0.0")


# --------------------------------------------------
# DYNAMIC INPUT SCHEMA
# --------------------------------------------------

Numeric = StrictInt | StrictFloat

Instance = create_model(
    "Instance",
    __config__=ConfigDict(extra="forbid"),
    **{feature: (Numeric, ...) for feature in FEATURES},
)


class PredictRequest(BaseModel):
    instances: list[Instance] = Field(
        ...,
        min_length=1,
        max_length=MAX_BATCH,
    )


class Prediction(BaseModel):
    predicted_sales: float


class PredictResponse(BaseModel):
    model_name: str
    model_version: str
    target: str
    predictions: list[Prediction]


# --------------------------------------------------
# FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI(
    title=f"Sales Forecasting API — {DATASET_NAME}",
    description="Sales prediction API powered by ONNX Runtime.",
    version="1.0.0",
)

# --------------------------------------------------
# PROMETHEUS METRICS
# --------------------------------------------------

PREDICTIONS_TOTAL = Counter(
    "ml_predictions_total",
    "Total number of successful sales predictions.",
    ["model_name", "model_version"],
)
INFERENCE_LATENCY = Histogram(
    "ml_inference_latency_seconds",
    "ONNX inference duration in seconds.",
    ["model_name", "model_version"],
)
PREDICTION_SALES = Histogram(
    "ml_prediction_sales",
    "Distribution of predicted sales values.",
    ["model_name", "model_version"],
)
MODEL_INFO = Gauge(
    "ml_model_info",
    "Information about the loaded sales forecasting model.",
    ["model_name", "model_version", "target"],
)
MODEL_INFO.labels(MODEL_NAME, MODEL_VERSION, TARGET).set(1)

app.mount("/metrics", make_asgi_app())


# --------------------------------------------------
# ONNX INFERENCE
# --------------------------------------------------


def score(rows: list[dict[str, Any]]) -> np.ndarray:
    """Predict Daily_Sales for one or multiple observations."""

    values = []

    for row in rows:
        observation = []

        for feature in FEATURES:
            value = row[feature]

            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"Invalid numeric value for {feature}.")

            if not math.isfinite(float(value)):
                raise ValueError(f"Non-finite value for {feature}.")

            observation.append(float(value))

        values.append(observation)

    X = np.asarray(values, dtype=np.float32)

    predictions = session.run(
        [OUTPUT_NAME],
        {INPUT_NAME: X},
    )[0]

    predictions = np.asarray(predictions).reshape(-1)

    if len(predictions) != len(rows):
        raise RuntimeError("Prediction count mismatch.")

    if not np.isfinite(predictions).all():
        raise RuntimeError("Model produced non-finite predictions.")

    return predictions


# --------------------------------------------------
# ENDPOINTS
# --------------------------------------------------


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": True,
    }


@app.get("/metadata")
def get_metadata():
    return {
        "api_version": API_VERSION,
        "dataset": DATASET_NAME,
        "target": TARGET,
        "problem_type": "regression",
        "features": FEATURES,
        "model": metadata,
    }


@app.get("/version")
def version():
    return {"version": API_VERSION, "model_version": MODEL_VERSION}


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    rows = [instance.model_dump() for instance in request.instances]

    start_time = time.perf_counter()

    try:
        predictions = score(rows)
        INFERENCE_LATENCY.labels(MODEL_NAME, MODEL_VERSION).observe(
            time.perf_counter() - start_time
        )
        PREDICTIONS_TOTAL.labels(MODEL_NAME, MODEL_VERSION).inc(len(predictions))
        for value in predictions:
            PREDICTION_SALES.labels(MODEL_NAME, MODEL_VERSION).observe(float(value))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="ONNX inference failed.",
        ) from exc

    return PredictResponse(
        model_name=MODEL_NAME,
        model_version=MODEL_VERSION,
        target=TARGET,
        predictions=[Prediction(predicted_sales=float(value)) for value in predictions],
    )


print(f"Sales Forecasting API loaded: {MODEL_NAME} v{MODEL_VERSION}")
print(f"Target: {TARGET}")
print(f"Features: {len(FEATURES)}")
