"""Export du modèle Gradient Boosting de MLflow vers ONNX."""

import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path

import mlflow
import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
from mlflow import MlflowClient
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]
MODEL_NAME = "sales-forecasting-model"
MODEL_VERSION = "5"
MODEL_ALIAS = "champion"
TARGET = "Daily_Sales"
TARGET_OPSET = 17

MODEL_DIR = ROOT / "packaging" / "model"
X_TEST_PATH = ROOT / "data" / "processed" / "X_test.parquet"

EXPECTED_FEATURES = [
    "Year",
    "Month",
    "Day",
    "Weekday",
    "DayOfYear",
    "Is_Weekend",
    "Trend",
]

MLFLOW_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://localhost:5000",
)


# --------------------------------------------------
# 1. CONNECTION TO MLFLOW
# --------------------------------------------------

print("=" * 60)
print("STEP 1 - CONNECTING TO MLFLOW")
print("=" * 60)

mlflow.set_tracking_uri(MLFLOW_URI)
client = MlflowClient(tracking_uri=MLFLOW_URI)

registered = client.get_model_version(
    name=MODEL_NAME,
    version=MODEL_VERSION,
)

champion = client.get_model_version_by_alias(
    MODEL_NAME,
    MODEL_ALIAS,
)

if str(champion.version) != MODEL_VERSION:
    raise RuntimeError(
        f"Champion points to version {champion.version}, "
        f"but this export requires version {MODEL_VERSION}."
    )

run = client.get_run(registered.run_id)

model_uri = f"models:/{MODEL_NAME}/{MODEL_VERSION}"

print("Model name :", MODEL_NAME)
print("Model version :", MODEL_VERSION)
print("Alias :", MODEL_ALIAS)
print("Run ID :", registered.run_id)
print("Model status :", registered.status)

# Download and load the exact registered version.
model = mlflow.sklearn.load_model(model_uri)

print("Estimator :", type(model).__name__)


# --------------------------------------------------
# 2. CHECK THE FEATURE SCHEMA
# --------------------------------------------------

print("\n" + "=" * 60)
print("STEP 2 - CHECKING FEATURES")
print("=" * 60)

X_test = pd.read_parquet(X_TEST_PATH)

features = list(model.feature_names_in_)

if features != EXPECTED_FEATURES:
    raise ValueError(
        f"Unexpected model features: {features}"
    )

if list(X_test.columns) != features:
    raise ValueError(
        "Test dataset columns do not match model feature order."
    )

if X_test.empty:
    raise ValueError("Test dataset is empty.")

if not np.isfinite(X_test.to_numpy(dtype=np.float64)).all():
    raise ValueError("Test dataset contains non-finite values.")

print("Features :", features)
print("Test rows :", len(X_test))
print("Test columns :", len(X_test.columns))


# --------------------------------------------------
# 3. CONVERT SKLEARN MODEL TO ONNX
# --------------------------------------------------

print("\n" + "=" * 60)
print("STEP 3 - CONVERTING SKLEARN TO ONNX")
print("=" * 60)

initial_types = [
    ("features", FloatTensorType([None, len(features)]))
]

onnx_model = convert_sklearn(
    model,
    initial_types=initial_types,
    target_opset=TARGET_OPSET,
)

# Validate ONNX graph.
onnx.checker.check_model(onnx_model)

MODEL_DIR.mkdir(parents=True, exist_ok=True)

onnx_path = MODEL_DIR / "model.onnx"
onnx_bytes = onnx_model.SerializeToString()
onnx_path.write_bytes(onnx_bytes)

print("ONNX exported :", onnx_path.relative_to(ROOT))
print("ONNX size :", f"{onnx_path.stat().st_size / 1024:.2f} KB")
print("Target opset :", TARGET_OPSET)


# --------------------------------------------------
# 4. VERIFY ONNX AGAINST SCIKIT-LEARN
# --------------------------------------------------

print("\n" + "=" * 60)
print("STEP 4 - VERIFYING PREDICTIONS")
print("=" * 60)

X_numpy = X_test.to_numpy(dtype=np.float32)

sklearn_predictions = model.predict(X_test)

session = ort.InferenceSession(
    str(onnx_path),
    providers=["CPUExecutionProvider"],
)

input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name

onnx_result = session.run(
    [output_name],
    {input_name: X_numpy},
)[0]

onnx_predictions = np.asarray(onnx_result).reshape(-1)

if len(sklearn_predictions) != len(onnx_predictions):
    raise RuntimeError("Prediction count mismatch.")

max_diff = float(
    np.max(np.abs(sklearn_predictions - onnx_predictions))
)

mean_diff = float(
    np.mean(np.abs(sklearn_predictions - onnx_predictions))
)

print("Scikit-learn predictions :", len(sklearn_predictions))
print("ONNX predictions :", len(onnx_predictions))
print("Maximum absolute difference :", f"{max_diff:.10f}")
print("Mean absolute difference :", f"{mean_diff:.10f}")

print("\nFirst five predictions:")

for index in range(min(5, len(X_test))):
    print(
        f"Row {index + 1}: "
        f"sklearn={sklearn_predictions[index]:.4f} | "
        f"ONNX={onnx_predictions[index]:.4f}"
    )

# Tolerance: 1 cent of sales.
TOLERANCE = 0.01

if max_diff > TOLERANCE:
    raise AssertionError(
        f"ONNX predictions differ from scikit-learn. "
        f"Maximum difference={max_diff:.10f}, "
        f"tolerance={TOLERANCE}."
    )

print("\nOK: ONNX predictions match scikit-learn.")


# --------------------------------------------------
# 5. SAVE MODEL METADATA
# --------------------------------------------------

metadata = {
    "dataset": "sales-forecasting-synthetic",
    "model_name": MODEL_NAME,
    "model_alias": MODEL_ALIAS,
    "model_version": MODEL_VERSION,
    "run_id": registered.run_id,
    "estimator": type(model).__name__,
    "problem_type": "regression",
    "target": TARGET,
    "features": features,
    "input_name": input_name,
    "output_name": output_name,
    "input_dtype": "float32",
    "output_dtype": str(onnx_predictions.dtype),
    "onnx_opset": TARGET_OPSET,
    "onnx_sha256": hashlib.sha256(onnx_bytes).hexdigest(),
    "validation": {
        "rows": len(X_test),
        "max_absolute_difference": max_diff,
        "mean_absolute_difference": mean_diff,
        "tolerance": TOLERANCE,
        "passed": True,
    },
    "training_metrics": run.data.metrics,
    "exported_at": datetime.now(UTC).isoformat(
        timespec="seconds"
    ),
}

metadata_path = MODEL_DIR / "metadata.json"

metadata_path.write_text(
    json.dumps(metadata, indent=4, ensure_ascii=False)
)

print("\n" + "=" * 60)
print("EXPORT COMPLETED SUCCESSFULLY")
print("=" * 60)
print("Model :", onnx_path)
print("Metadata :", metadata_path)
print("SHA256 :", metadata["onnx_sha256"])
print("Validation :", metadata["validation"])
