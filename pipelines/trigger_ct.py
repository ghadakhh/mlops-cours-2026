"""Webhook et CLI de déclenchement du Continuous Training."""

import argparse
import hmac
import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import httpx
import uvicorn
from fastapi import FastAPI, Header, HTTPException
from kfp import Client
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
PIPELINE_FILE = ROOT / "ct_pipeline.yaml"
REPORT_DIR = ROOT / "reports" / "drift"
EVENT_FILE = REPORT_DIR / "drift_event.json"

KFP_HOST = os.getenv("KFP_HOST", "http://localhost:8080")
KFP_EXPERIMENT = os.getenv("CT_KFP_EXPERIMENT", "sales-ct")
WEBHOOK_HOST = os.getenv("CT_WEBHOOK_HOST", "0.0.0.0")
WEBHOOK_PORT = int(os.getenv("CT_WEBHOOK_PORT", "8095"))

MODEL_NAME = "gradient_boost"
MLFLOW_MODEL_NAME = "sales-forecasting-model"

app = FastAPI(
    title="Sales Continuous Training Webhook",
    version="1.0.0",
)

RUNS = {}


class DriftEvent(BaseModel):
    event_id: str = Field(default_factory=lambda: str(uuid4()))
    timestamp: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    drift_detected: bool
    n_columns: int = Field(ge=0)
    n_drifted: int = Field(ge=0)
    share_drifted: float = Field(ge=0.0, le=1.0)
    source: str = "local-drift-detection"


def check_token(authorization: str | None) -> None:
    expected = os.getenv("CT_WEBHOOK_TOKEN", "")
    if not expected:
        raise HTTPException(
            status_code=503,
            detail="CT_WEBHOOK_TOKEN is not configured",
        )

    supplied = ""
    if authorization and authorization.startswith("Bearer "):
        supplied = authorization.removeprefix("Bearer ").strip()

    if not hmac.compare_digest(supplied, expected):
        raise HTTPException(status_code=401, detail="Unauthorized")


def launch_pipeline(event: DriftEvent) -> dict:
    if not PIPELINE_FILE.is_file():
        raise RuntimeError(f"Pipeline package not found: {PIPELINE_FILE}")

    client = Client(host=KFP_HOST)

    experiment = client.create_experiment(name=KFP_EXPERIMENT)

    arguments = {
        "data_uri": "",
        "trigger_source": event.source,
        "model_name": MODEL_NAME,
        "n_estimators": 50,
        "max_depth": 2,
        "learning_rate": 0.1,
        "r2_threshold": 0.45,
        "max_mae_increase": 0.0,
    }

    run = client.create_run_from_pipeline_package(
        pipeline_file=str(PIPELINE_FILE),
        arguments=arguments,
        run_name=f"sales-ct-{event.event_id[:8]}",
        experiment_id=experiment.experiment_id,
        enable_caching=False,
    )

    result = {
        "event_id": event.event_id,
        "run_id": run.run_id,
        "experiment_id": experiment.experiment_id,
        "pipeline": PIPELINE_FILE.name,
        "model_name": MLFLOW_MODEL_NAME,
        "status": "submitted",
    }

    RUNS[run.run_id] = result
    return result


@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "sales-ct-webhook",
        "kfp_host": KFP_HOST,
    }


@app.post("/drift")
def receive_drift(
    event: DriftEvent,
    authorization: str | None = Header(default=None),
):
    check_token(authorization)

    if not event.drift_detected:
        return {
            "status": "ignored",
            "reason": "No data drift detected",
            "event_id": event.event_id,
        }

    try:
        result = launch_pipeline(event)
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Unable to submit KFP pipeline: {exc}",
        ) from exc

    return result


@app.get("/runs")
def list_runs(
    authorization: str | None = Header(default=None),
):
    check_token(authorization)
    return {"runs": list(RUNS.values())}


def detect_drift() -> dict:
    """Run the existing project drift detector on processed Parquet files."""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    reference = ROOT / "data" / "processed" / "X_train.parquet"
    current = ROOT / "data" / "processed" / "X_test.parquet"

    if not reference.is_file() or not current.is_file():
        raise FileNotFoundError("X_train.parquet or X_test.parquet is missing")

    command = [
        sys.executable,
        "-m",
        "src.detect_drift",
        str(reference),
        str(current),
        "--ks-alpha",
        "0.05",
        "--psi-threshold",
        "0.25",
        "--drift-share",
        "0.10",
        "--no-fail",
    ]

    subprocess.run(command, cwd=ROOT, check=True)

    report_file = ROOT / "reports" / "drift.json"
    summary = json.loads(report_file.read_text(encoding="utf-8"))

    event = DriftEvent(
        drift_detected=bool(summary["drift_detected"]),
        n_columns=int(summary["n_columns"]),
        n_drifted=int(summary["n_drifted"]),
        share_drifted=float(summary["share_drifted"]),
    )

    EVENT_FILE.write_text(
        event.model_dump_json(indent=2),
        encoding="utf-8",
    )

    return event.model_dump()


def simulate_event() -> dict:
    """Create a simulated drift event for webhook testing."""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    event = DriftEvent(
        drift_detected=True,
        n_columns=7,
        n_drifted=2,
        share_drifted=2 / 7,
        source="simulation",
    )

    EVENT_FILE.write_text(
        event.model_dump_json(indent=2),
        encoding="utf-8",
    )

    return event.model_dump()


def send_event() -> dict:
    token = os.getenv("CT_WEBHOOK_TOKEN", "")
    if not token:
        raise RuntimeError("CT_WEBHOOK_TOKEN is not configured")

    if not EVENT_FILE.is_file():
        raise FileNotFoundError(
            f"Event file not found: {EVENT_FILE}. Run simulate or detect first."
        )

    event = json.loads(EVENT_FILE.read_text(encoding="utf-8"))
    url = f"http://127.0.0.1:{WEBHOOK_PORT}/drift"

    response = httpx.post(
        url,
        json=event,
        headers={"Authorization": f"Bearer {token}"},
        timeout=30.0,
    )
    response.raise_for_status()
    return response.json()


def main():
    parser = argparse.ArgumentParser(description="Sales Continuous Training trigger")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("simulate", help="Create a simulated drift event")
    subparsers.add_parser("detect", help="Detect drift on processed Parquet data")
    subparsers.add_parser("send", help="Send the saved event to the webhook")
    subparsers.add_parser("serve", help="Start the CT webhook")

    args = parser.parse_args()

    if args.command == "simulate":
        print(json.dumps(simulate_event(), indent=2))

    elif args.command == "detect":
        print(json.dumps(detect_drift(), indent=2))

    elif args.command == "send":
        print(json.dumps(send_event(), indent=2))

    elif args.command == "serve":
        uvicorn.run(
            app,
            host=WEBHOOK_HOST,
            port=WEBHOOK_PORT,
        )


if __name__ == "__main__":
    main()
