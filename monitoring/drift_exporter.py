import json
import subprocess
import sys
from pathlib import Path

from prometheus_client import CollectorRegistry, Gauge, push_to_gateway

ROOT = Path("/app")
SCRIPT = ROOT / "monitoring/drift_detection.py"

subprocess.run([sys.executable, str(SCRIPT)], check=True)

status = json.loads(
    (ROOT / "reports/drift/drift_status.json").read_text()
)

registry = CollectorRegistry()

drift = Gauge(
    "sales_data_drift_detected",
    "Whether sales data drift was detected",
    registry=registry,
)
drift.set(int(status["drift_detected"]))

rows = Gauge(
    "sales_drift_current_rows",
    "Number of current rows checked",
    registry=registry,
)
rows.set(status["current_rows"])

features = Gauge(
    "sales_drift_features_checked",
    "Number of features checked for drift",
    registry=registry,
)
features.set(len(status["features_checked"]))

push_to_gateway(
    "prometheus-pushgateway.monitoring:9091",
    job="sales-drift",
    registry=registry,
)

print("Sales drift metrics pushed successfully.")
