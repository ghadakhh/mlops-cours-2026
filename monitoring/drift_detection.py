import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

ROOT = Path(__file__).resolve().parents[1]
REFERENCE_PATH = ROOT / "data/processed/X_train.parquet"
CURRENT_PATH = ROOT / "data/processed/X_test.parquet"
OUTPUT_DIR = ROOT / "reports/drift"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

reference = pd.read_parquet(REFERENCE_PATH)
current = pd.read_parquet(CURRENT_PATH)

# Compare only shared numeric features.
columns = [
    c
    for c in reference.columns
    if c in current.columns
    and pd.api.types.is_numeric_dtype(reference[c])
    and pd.api.types.is_numeric_dtype(current[c])
]

if not columns:
    raise ValueError("No shared numeric features available for drift detection.")

reference = reference[columns].replace([float("inf"), float("-inf")], pd.NA)
current = current[columns].replace([float("inf"), float("-inf")], pd.NA)
reference = reference.dropna(axis=1, how="all").dropna()
current = current.dropna(axis=1, how="all").dropna()

common = [c for c in reference.columns if c in current.columns]
reference = reference[common]
current = current[common]

if not common or reference.empty or current.empty:
    raise ValueError("Insufficient valid data for drift detection.")

report = Report(metrics=[DataDriftPreset()])
result = report.run(reference_data=reference, current_data=current)

json_path = OUTPUT_DIR / "drift_report.json"
html_path = OUTPUT_DIR / "drift_report.html"

result.save_json(str(json_path))
result.save_html(str(html_path))

data = json.loads(json_path.read_text())
drift_detected = False


def search_drift(obj):
    global drift_detected
    if isinstance(obj, dict):
        if obj.get("type") == "drift" and obj.get("value") is True:
            drift_detected = True
        for value in obj.values():
            search_drift(value)
    elif isinstance(obj, list):
        for value in obj:
            search_drift(value)


search_drift(data)

summary = {
    "timestamp": datetime.now(UTC).isoformat(),
    "drift_detected": drift_detected,
    "reference_rows": len(reference),
    "current_rows": len(current),
    "features_checked": common,
    "drift_score": int(drift_detected),
}

(OUTPUT_DIR / "drift_status.json").write_text(json.dumps(summary, indent=2))

print(json.dumps(summary, indent=2))
print(f"HTML report: {html_path}")
