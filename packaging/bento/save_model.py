"""Register MLflow sales forecasting model in the BentoML Model Store."""

import json
import os
from pathlib import Path

import bentoml
import mlflow
import mlflow.sklearn
import yaml

ROOT = Path(__file__).resolve().parents[2]

# Load project configuration
with (ROOT / "sales_dataset.yaml").open(encoding="utf-8") as f:
    config = yaml.safe_load(f)

metadata = json.loads(
    (ROOT / "packaging/model/metadata.json").read_text(encoding="utf-8")
)

features = config["model"]["features"]

if metadata["problem_type"] != "regression":
    raise ValueError("Expected a regression model.")

if features != metadata["features"]:
    raise ValueError("Feature mismatch between dataset and model metadata.")

if str(metadata["model_version"]) != "5":
    raise ValueError("Expected the already validated MLflow model version 5.")

# Load the exact model version from MLflow
mlflow.set_tracking_uri(
    os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
)

model_uri = (
    f"models:/{metadata['model_name']}/{metadata['model_version']}"
)

print(f"Loading model: {model_uri}")
model = mlflow.sklearn.load_model(model_uri)

# Save the model and its inference contract in BentoML
saved = bentoml.sklearn.save_model(
    "sales_forecasting_model",
    model,
    labels={
        "mlflow_model": metadata["model_name"],
        "mlflow_version": str(metadata["model_version"]),
        "project": "sales-forecasting",
    },
    metadata={
        "dataset": config["name"],
        "model_name": metadata["model_name"],
        "model_version": str(metadata["model_version"]),
        "problem_type": "regression",
        "target": config["target"]["column"],
        "features": features,
        "estimator": metadata["estimator"],
    },
)

print(f"Saved to BentoML model store: {saved.tag}")
