from pathlib import Path

import yaml
from kfp import compiler, dsl
from kfp.dsl import Artifact, Dataset, Input, Output

from pipelines.components import (
    IMAGE,
    evaluate_model,
    train_model,
)

PARAMS = yaml.safe_load(Path("params.yaml").read_text(encoding="utf-8"))
DRIFT = PARAMS["drift"]
MODEL_REGISTRY_NAME = "sales-forecasting-model"


@dsl.component(base_image=IMAGE)
def ingest_ct_data(
    raw_data: Output[Artifact],
    trigger_source: str = "manual",
    data_uri: str = "",
):
    """Prépare le dataset Sales utilisé par le déclenchement CT."""
    import json
    import shutil
    from pathlib import Path

    source = Path("/app/data/raw/Sales_MLOps_Synthetic_2020_2022.xlsx")
    destination = Path(raw_data.path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)

    metadata = {
        "source": trigger_source,
        "data_uri": data_uri,
        "dataset": source.name,
        "rows_source": "Sales synthetic dataset",
    }
    raw_data.metadata.update(metadata)
    print(json.dumps(metadata, indent=2))


@dsl.component(base_image=IMAGE)
def validate_ct_data(
    raw_data: Input[Artifact],
    report: Output[Artifact],
    html: Output[Artifact],
    checks: Output[Artifact],
):
    """Valide le fichier réellement reçu depuis l'ingestion CT."""
    import json
    import shutil
    import subprocess
    from pathlib import Path

    work = Path("/tmp/ct-validation")
    work.mkdir(parents=True, exist_ok=True)

    shutil.copytree("/app/src", work / "src", dirs_exist_ok=True)
    shutil.copytree("/app/gx", work / "gx", dirs_exist_ok=True)

    dataset = work / "input.xlsx"
    shutil.copyfile(raw_data.path, dataset)

    subprocess.run(
        ["python", "-m", "src.run_gx_validation", str(dataset)],
        cwd=work,
        check=True,
    )

    report_json = work / "reports/gx_validation.json"
    report_html = work / "reports/gx_validation.html"

    summary = json.loads(report_json.read_text(encoding="utf-8"))

    for source, destination in (
        (report_json, report.path),
        (report_html, html.path),
    ):
        Path(destination).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)

    Path(checks.path).write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    if not summary["success"]:
        raise ValueError("La validation Great Expectations a échoué.")


@dsl.component(base_image=IMAGE)
def prepare_ct_data(
    raw_data: Input[Artifact],
    X_train: Output[Dataset],
    X_test: Output[Dataset],
    y_train: Output[Dataset],
    y_test: Output[Dataset],
):
    """Prépare les données CT à partir de l'artefact d'ingestion."""
    import shutil
    from pathlib import Path

    import pandas as pd

    dataset = Path("/tmp/ct-sales.xlsx")
    shutil.copyfile(raw_data.path, dataset)

    df = pd.read_excel(dataset)
    df["Order Date"] = pd.to_datetime(df["Order Date"])
    df["Date"] = df["Order Date"].dt.normalize()

    daily = df.groupby("Date")["Daily_Sales"].first().reset_index().sort_values("Date")

    daily["Year"] = daily["Date"].dt.year
    daily["Month"] = daily["Date"].dt.month
    daily["Day"] = daily["Date"].dt.day
    daily["Weekday"] = daily["Date"].dt.day_of_week
    daily["DayOfYear"] = daily["Date"].dt.day_of_year
    daily["Is_Weekend"] = (daily["Weekday"] >= 5).astype(int)
    daily["Trend"] = range(len(daily))

    features = [
        "Year",
        "Month",
        "Day",
        "Weekday",
        "DayOfYear",
        "Is_Weekend",
        "Trend",
    ]

    train_mask = daily["Date"] < "2022-01-01"

    outputs = (
        (daily.loc[train_mask, features], X_train),
        (daily.loc[~train_mask, features], X_test),
        (daily.loc[train_mask, ["Daily_Sales"]], y_train),
        (daily.loc[~train_mask, ["Daily_Sales"]], y_test),
    )

    for frame, artifact in outputs:
        Path(artifact.path).parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(artifact.path, index=False)

    print(f"Jours préparés : {len(daily)}")
    print(f"Train : {int(train_mask.sum())}")
    print(f"Test : {int((~train_mask).sum())}")


@dsl.component(base_image=IMAGE)
def register_challenger(
    run_info: Input[Artifact],
    evaluation_report: Input[Artifact],
    model_version: Output[Artifact],
    model_name: str = "sales-forecasting-model",
):
    """Enregistre le modèle candidat sans modifier le champion."""
    import json
    import os

    import mlflow
    from mlflow.tracking import MlflowClient

    tracking_uri = os.getenv(
        "MLFLOW_TRACKING_URI",
        "http://mlflow.mlflow.svc.cluster.local:5000",
    )
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)

    with open(run_info.path, encoding="utf-8") as file:
        run_data = json.load(file)
    run_id = run_data["run_id"]

    registered = mlflow.register_model(
        model_uri=f"runs:/{run_id}/sales_model",
        name=model_name,
    )

    client.set_registered_model_alias(
        model_name,
        "challenger",
        registered.version,
    )

    result = {
        "model_name": model_name,
        "version": str(registered.version),
        "run_id": run_id,
        "alias": "challenger",
    }

    with open(model_version.path, "w", encoding="utf-8") as file:
        json.dump(result, file, indent=2)

    print(json.dumps(result, indent=2))


@dsl.component(base_image=IMAGE)
def promotion_gate(
    run_info: Input[Artifact],
    model_version: Input[Artifact],
    promotion_report: Output[Artifact],
    model_name: str = "sales-forecasting-model",
    r2_threshold: float = 0.45,
    max_mae_increase: float = 0.0,
):
    """Compare le challenger au champion avant toute promotion."""
    import json
    import os

    import mlflow
    from mlflow.tracking import MlflowClient

    tracking_uri = os.getenv(
        "MLFLOW_TRACKING_URI",
        "http://mlflow.mlflow.svc.cluster.local:5000",
    )
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)

    with open(run_info.path, encoding="utf-8") as file:
        run_data = json.load(file)
    with open(model_version.path, encoding="utf-8") as file:
        version_data = json.load(file)

    challenger_run = client.get_run(run_data["run_id"])
    challenger_metrics = challenger_run.data.metrics

    challenger_r2 = float(challenger_metrics["R2"])
    challenger_mae = float(challenger_metrics["MAE"])

    previous_version = None
    champion_r2 = None
    champion_mae = None

    try:
        champion = client.get_model_version_by_alias(model_name, "champion")
        previous_version = str(champion.version)

        champion_run = client.get_run(champion.run_id)
        champion_metrics = champion_run.data.metrics

        champion_r2 = float(champion_metrics["R2"])
        champion_mae = float(champion_metrics["MAE"])

        mae_limit = champion_mae * (1.0 + max_mae_increase)
        approved = (
            challenger_r2 >= r2_threshold
            and challenger_r2 >= champion_r2
            and challenger_mae <= mae_limit
        )
    except Exception as exc:
        # Sans champion existant, le seuil R2 constitue le premier gate.
        print(f"Comparaison champion indisponible : {exc}")
        approved = challenger_r2 >= r2_threshold

    if approved:
        client.set_registered_model_alias(
            model_name,
            "champion",
            version_data["version"],
        )
        status = "promoted"
    else:
        status = "rejected"

    report = {
        "status": status,
        "model_name": model_name,
        "challenger_version": version_data["version"],
        "previous_champion_version": previous_version,
        "challenger_R2": challenger_r2,
        "challenger_MAE": challenger_mae,
        "champion_R2": champion_r2,
        "champion_MAE": champion_mae,
        "r2_threshold": r2_threshold,
        "max_mae_increase": max_mae_increase,
    }

    with open(promotion_report.path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)

    print(json.dumps(report, indent=2))


@dsl.pipeline(
    name="sales-continuous-training",
    description=(
        "Continuous Training Sales : ingestion, validation, préparation, "
        "entraînement, évaluation, enregistrement challenger et promotion."
    ),
)
def ct_pipeline(
    data_uri: str = "",
    trigger_source: str = "manual",
    model_name: str = "gradient_boost",
    n_estimators: int = 50,
    max_depth: int = 2,
    learning_rate: float = 0.1,
    r2_threshold: float = 0.45,
    max_mae_increase: float = 0.0,
):
    ingest_task = ingest_ct_data(
        trigger_source=trigger_source,
        data_uri=data_uri,
    )
    ingest_task.set_caching_options(enable_caching=False)

    validation_task = validate_ct_data(raw_data=ingest_task.outputs["raw_data"])
    validation_task.after(ingest_task)
    validation_task.set_caching_options(enable_caching=False)

    prepare_task = prepare_ct_data(raw_data=ingest_task.outputs["raw_data"])
    prepare_task.after(validation_task)
    prepare_task.set_caching_options(enable_caching=False)

    train_task = train_model(
        X_train=prepare_task.outputs["X_train"],
        X_test=prepare_task.outputs["X_test"],
        y_train=prepare_task.outputs["y_train"],
        y_test=prepare_task.outputs["y_test"],
        model_name=model_name,
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
    )
    train_task.set_caching_options(enable_caching=False)

    evaluate_task = evaluate_model(
        metrics_input=train_task.outputs["metrics_output"],
        r2_threshold=r2_threshold,
    )
    evaluate_task.after(train_task)

    register_task = register_challenger(
        run_info=train_task.outputs["run_info_output"],
        evaluation_report=evaluate_task.outputs["evaluation_report"],
    )
    register_task.after(evaluate_task)
    register_task.set_caching_options(enable_caching=False)

    gate_task = promotion_gate(
        run_info=train_task.outputs["run_info_output"],
        model_version=register_task.outputs["model_version"],
        r2_threshold=r2_threshold,
        max_mae_increase=max_mae_increase,
    )
    gate_task.after(register_task)
    gate_task.set_caching_options(enable_caching=False)


if __name__ == "__main__":
    compiler.Compiler().compile(
        pipeline_func=ct_pipeline,
        package_path="ct_pipeline.yaml",
    )
    print("Pipeline CT compilé avec succès.")
