"""Benchmark sklearn vs ONNX Runtime for sales forecasting."""

import json
import os
import platform
import time
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import onnxruntime as ort
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
N = int(os.getenv("BENCHMARK_ITERATIONS", "1000"))
WARMUP = 10
TOLERANCE = 0.01

# Configuration
with (ROOT / "sales_dataset.yaml").open(encoding="utf-8") as f:
    import yaml
    config = yaml.safe_load(f)

features = config["model"]["features"]
target = config["target"]["column"]

metadata = json.loads(
    (ROOT / "packaging/model/metadata.json").read_text(encoding="utf-8")
)

if metadata["problem_type"] != "regression":
    raise ValueError("This benchmark expects a regression model.")

if features != metadata["features"]:
    raise ValueError("Feature mismatch between dataset and ONNX metadata.")

# Données de test
X = pd.read_parquet(ROOT / "data/processed/X_test.parquet")
X = X[features]

if len(X) < 100:
    raise ValueError("At least 100 test observations are required.")

x1 = X.iloc[[0]]
x100 = X.iloc[:100]

f1 = x1.to_numpy(dtype=np.float32)
f100 = x100.to_numpy(dtype=np.float32)

# Chargement du modèle scikit-learn depuis MLflow
tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
mlflow.set_tracking_uri(tracking_uri)

model_uri = (
    f"models:/{metadata['model_name']}/{metadata['model_version']}"
)

print(f"Loading MLflow model: {model_uri}")
sk_model = mlflow.sklearn.load_model(model_uri)

# Chargement du modèle ONNX
onnx_path = ROOT / "packaging/model/model.onnx"
onnx_session = ort.InferenceSession(
    str(onnx_path),
    providers=["CPUExecutionProvider"],
)

input_name = metadata["input_name"]
output_name = metadata["output_name"]

def sklearn_predict_one():
    return sk_model.predict(x1)

def onnx_predict_one():
    return onnx_session.run(
        [output_name], {input_name: f1}
    )

def onnx_predict_batch():
    return onnx_session.run(
        [output_name], {input_name: f100}
    )

# Vérification de cohérence avant le benchmark
sk_prediction = np.asarray(sklearn_predict_one()).reshape(-1)
onnx_prediction = np.asarray(onnx_predict_one()[0]).reshape(-1)

max_diff = float(np.max(np.abs(sk_prediction - onnx_prediction)))

print(f"Sklearn prediction: {sk_prediction[0]:.6f}")
print(f"ONNX prediction:    {onnx_prediction[0]:.6f}")
print(f"Maximum difference: {max_diff:.8f}")

if not np.allclose(
    sk_prediction, onnx_prediction, atol=TOLERANCE, rtol=0
):
    raise RuntimeError(
        f"Sklearn and ONNX predictions differ by {max_diff:.8f}."
    )

print("Prediction equivalence: OK")

# Fonction de mesure
def benchmark(name, function):
    for _ in range(WARMUP):
        function()

    timings = []

    for _ in range(N):
        start = time.perf_counter()
        function()
        timings.append((time.perf_counter() - start) * 1000)

    values = np.asarray(timings)

    return {
        "name": name,
        "p50": float(np.percentile(values, 50)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
    }

# Trois backends demandés
results = [
    benchmark("sklearn_pipeline", sklearn_predict_one),
    benchmark("onnx_python", onnx_predict_one),
    benchmark("onnx_batch_100", onnx_predict_batch),
]

speedup = results[0]["p50"] / results[1]["p50"]

# Affichage
header = f"{'Backend':<22} {'P50':>10} {'P95':>10} {'P99':>10} (ms)"
print("\n" + header)
print("-" * len(header))

for result in results:
    print(
        f"{result['name']:<22}"
        f"{result['p50']:>10.3f}"
        f"{result['p95']:>10.3f}"
        f"{result['p99']:>10.3f}"
    )

print(f"\nONNX vs sklearn (P50, 1 row): x{speedup:.1f}")

# Génération du rapport
report = ROOT / "reports/benchmark.md"
report.parent.mkdir(parents=True, exist_ok=True)

table_rows = "\n".join(
    f"| {r['name']} | {r['p50']:.3f} | "
    f"{r['p95']:.3f} | {r['p99']:.3f} |"
    for r in results
)

report_content = f"""# Benchmark de latence — Sales Forecasting

## Configuration

- Modèle : {metadata['model_name']}
- Version : {metadata['model_version']}
- Estimateur : {metadata['estimator']}
- Cible : {target}
- Nombre de features : {len(features)}
- Nombre de mesures par backend : {N}
- Appels de chauffe : {WARMUP}
- Observations utilisées : 1 et 100
- Python : {platform.python_version()}
- Machine : {platform.processor() or platform.machine()}

## Cohérence des prédictions

- Prédiction scikit-learn : {sk_prediction[0]:.6f}
- Prédiction ONNX : {onnx_prediction[0]:.6f}
- Différence absolue : {max_diff:.8f}
- Tolérance : {TOLERANCE}
- Résultat : PASS

## Résultats de latence

| Backend | P50 (ms) | P95 (ms) | P99 (ms) |
|---|---:|---:|---:|
{table_rows}

## Analyse

Accélération ONNX par rapport à scikit-learn sur une observation
(P50) : x{speedup:.2f}.

Le backend ONNX batch traite 100 observations par appel.
Ses résultats ne sont donc pas directement comparables à une
prédiction unitaire.

Les mesures représentent le temps d'inférence local, hors latence HTTP.
"""

report.write_text(report_content, encoding="utf-8")

print(f"\nReport written: {report.relative_to(ROOT)}")
