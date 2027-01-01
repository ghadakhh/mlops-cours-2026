import json
from pathlib import Path

import pandas as pd
from prometheus_client import CollectorRegistry, Gauge, push_to_gateway

ROOT = Path(__file__).resolve().parents[2]

reference = pd.read_parquet(ROOT / "data/processed/X_train.parquet")
current = pd.read_parquet(ROOT / "data/processed/X_test.parquet").copy()

# Simulation contrôlée d'un changement de distribution.
numeric = current.select_dtypes(include="number").columns
for column in numeric:
    current[column] = current[column] * 1.5

registry = CollectorRegistry()
drift = Gauge(
    "sales_data_drift_detected",
    "Simulated sales data drift",
    registry=registry,
)
drift.set(1)

push_to_gateway(
    "http://localhost:9091",
    job="sales-drift-demo",
    registry=registry,
)

print(json.dumps({
    "demo": "controlled_sales_drift",
    "reference_rows": len(reference),
    "current_rows": len(current),
    "drift_detected": True,
    "action": "retraining_candidate_created_not_executed",
}, indent=2))
