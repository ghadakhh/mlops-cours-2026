import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import boto3
import mlflow
from botocore.config import Config
from mlflow.tracking import MlflowClient

DATASET = Path("/app/data/raw/Sales_MLOps_Synthetic_2020_2022.xlsx")
SRC = Path("/app/src")

BUCKET = os.getenv("S3_BUCKET", "sales-data")
PREFIX = os.environ["AIRFLOW_RUN_PREFIX"].strip("/")

MLFLOW_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://mlflow.mlflow.svc.cluster.local:5000",
)

s3 = boto3.client(
    "s3",
    endpoint_url=os.getenv("AWS_ENDPOINT_URL", "http://s3.storage:8333"),
    region_name=os.getenv("AWS_DEFAULT_REGION", "us-east-1"),
    config=Config(s3={"addressing_style": "path"}),
)


def upload(local_path, key):
    s3.upload_file(str(local_path), BUCKET, f"{PREFIX}/{key}")
    print(f"S3 upload : {key}", flush=True)


def download(key, local_path):
    local_path = Path(local_path)
    local_path.parent.mkdir(parents=True, exist_ok=True)
    s3.download_file(BUCKET, f"{PREFIX}/{key}", str(local_path))
    print(f"S3 download : {key}", flush=True)


def run_module(module, work, extra_args=None):
    env = os.environ.copy()
    env["MLFLOW_TRACKING_URI"] = MLFLOW_URI

    command = [sys.executable, "-m", module]
    if extra_args:
        command.extend(extra_args)

    print("Exécution :", " ".join(command), flush=True)
    subprocess.run(command, cwd=work, env=env, check=True)


def prepare_workspace(work):
    shutil.copytree(SRC, work / "src", dirs_exist_ok=True)

    dataset_destination = (
        work / "data/raw/Sales_MLOps_Synthetic_2020_2022.xlsx"
    )
    dataset_destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(DATASET, dataset_destination)


def validate():
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        prepare_workspace(work)

        run_module("src.validate_data", work)

        report = work / "reports/validation.json"
        result = json.loads(report.read_text(encoding="utf-8"))

        if not result["success"]:
            raise RuntimeError("Validation des données échouée.")

        upload(report, "validation/validation.json")
        print("Validation terminée :", result, flush=True)


def prepare():
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        prepare_workspace(work)

        validation_file = work / "reports/validation.json"
        download("validation/validation.json", validation_file)

        validation = json.loads(
            validation_file.read_text(encoding="utf-8")
        )
        if not validation["success"]:
            raise RuntimeError("La validation préalable a échoué.")

        run_module("src.prepare", work)

        processed = work / "data/processed"
        for name in [
            "X_train.parquet",
            "X_test.parquet",
            "y_train.parquet",
            "y_test.parquet",
        ]:
            upload(processed / name, f"prepared/{name}")

        print("Préparation terminée.", flush=True)


def train(args):
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        prepare_workspace(work)

        processed = work / "data/processed"

        for name in [
            "X_train.parquet",
            "X_test.parquet",
            "y_train.parquet",
            "y_test.parquet",
        ]:
            download(f"prepared/{name}", processed / name)

        run_module(
            "src.train",
            work,
            [
                "--model", args.model,
                "--n_estimators", str(args.n_estimators),
                "--max_depth", str(args.max_depth),
                "--learning_rate", str(args.learning_rate),
            ],
        )

        reports = work / "reports"
        run_info = json.loads(
            (reports / "mlflow_run.json").read_text()
        )

        client = MlflowClient(tracking_uri=MLFLOW_URI)
        client.set_tag(run_info["run_id"], "launched_by", "airflow")

        upload(reports / "metrics.json", "training/metrics.json")
        upload(reports / "mlflow_run.json", "training/mlflow_run.json")

        print("Entraînement terminé.", flush=True)


def evaluate(args):
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        metrics_file = work / "metrics.json"
        download("training/metrics.json", metrics_file)

        metrics = json.loads(metrics_file.read_text())

        for name in ["MAE", "RMSE", "R2"]:
            if name not in metrics:
                raise ValueError(f"Métrique manquante : {name}")

        approved = float(metrics["R2"]) >= args.r2_threshold

        evaluation = {
            "metrics": metrics,
            "r2_threshold": args.r2_threshold,
            "promotion_approved": approved,
        }

        report = work / "evaluation.json"
        report.write_text(json.dumps(evaluation, indent=4))

        upload(report, "evaluation/evaluation.json")
        print("Résultat de l'évaluation :", evaluation, flush=True)


def register():
    run_file = Path(tempfile.mktemp())
    evaluation_file = Path(tempfile.mktemp())

    try:
        download("training/mlflow_run.json", run_file)
        download("evaluation/evaluation.json", evaluation_file)

        run_info = json.loads(run_file.read_text())
        evaluation = json.loads(evaluation_file.read_text())

        run_id = run_info["run_id"]
        model_name = "sales-forecasting-model"

        mlflow.set_tracking_uri(MLFLOW_URI)
        client = MlflowClient(tracking_uri=MLFLOW_URI)

        client.set_tag(run_id, "launched_by", "airflow")

        registered = mlflow.register_model(
            model_uri=f"runs:/{run_id}/sales_model",
            name=model_name,
        )
        version = str(registered.version)

        client.set_registered_model_alias(
            model_name, "challenger", version
        )

        if evaluation["promotion_approved"]:
            client.set_registered_model_alias(
                model_name, "champion", version
            )
            print(f"Version {version} promue champion.")
        else:
            print("Modèle non promu : seuil R2 non atteint.")

        result = {
            "model_name": model_name,
            "version": version,
            "run_id": run_id,
            "promotion_approved": evaluation["promotion_approved"],
        }

        output = Path(tempfile.mktemp())
        try:
            output.write_text(json.dumps(result, indent=4))
            upload(output, "registration/model_version.json")
        finally:
            output.unlink(missing_ok=True)

        print("Enregistrement terminé :", result, flush=True)

    finally:
        run_file.unlink(missing_ok=True)
        evaluation_file.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage",
        choices=["validate", "prepare", "train", "evaluate", "register"],
    )
    parser.add_argument("--model", default="gradient_boost")
    parser.add_argument("--n_estimators", type=int, default=50)
    parser.add_argument("--max_depth", type=int, default=2)
    parser.add_argument("--learning_rate", type=float, default=0.1)
    parser.add_argument("--r2_threshold", type=float, default=0.7)

    args = parser.parse_args()

    if args.stage == "validate":
        validate()
    elif args.stage == "prepare":
        prepare()
    elif args.stage == "train":
        train(args)
    elif args.stage == "evaluate":
        evaluate(args)
    elif args.stage == "register":
        register()


if __name__ == "__main__":
    main()
