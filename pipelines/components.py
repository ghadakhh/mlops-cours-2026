
from kfp import dsl
from kfp.dsl import Input, Output, Dataset, Artifact, Metrics, HTML

IMAGE = "localhost:5001/sales-pipeline:1.3.0"

# Chemin du dataset intégré dans l'image Docker
DATASET_PATH = "/app/data/raw/Sales_MLOps_Synthetic_2020_2022.xlsx"


# ============================================================
# 1. VALIDATION DES DONNEES
# ============================================================

@dsl.component(base_image=IMAGE)
def validate_data(
    report: Output[Artifact],
    html: Output[HTML],
    checks: Output[Metrics],
):
    """Gate 1 : validation du contrat Sales avec Great Expectations."""

    import json
    import shutil
    import subprocess
    from pathlib import Path

    work = Path("/tmp/validation-work")
    work.mkdir(parents=True, exist_ok=True)

    # Copier le code et le contrat Great Expectations
    shutil.copytree("/app/src", work / "src", dirs_exist_ok=True)
    shutil.copytree("/app/gx", work / "gx", dirs_exist_ok=True)

    # Copier le dataset Sales
    data_path = work / "data/raw/Sales_MLOps_Synthetic_2020_2022.xlsx"
    data_path.parent.mkdir(parents=True, exist_ok=True)

    shutil.copyfile(
        "/app/data/raw/Sales_MLOps_Synthetic_2020_2022.xlsx",
        data_path,
    )

    # Exécuter Great Expectations.
    # Un code retour non nul fait échouer le composant KFP.
    subprocess.run(
        ["python", "-m", "src.run_gx_validation"],
        cwd=work,
        check=True,
    )

    # Lire le résumé de validation
    report_json = work / "reports/gx_validation.json"
    report_html = work / "reports/gx_validation.html"

    summary = json.loads(report_json.read_text(encoding="utf-8"))

    # Publier le rapport JSON
    Path(report.path).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(report_json, report.path)

    # Publier le rapport HTML dans l'interface KFP
    Path(html.path).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(report_html, html.path)

    # Publier les métriques de validation
    checks.log_metric("total_expectations", float(summary["total_expectations"]))
    checks.log_metric("passed", float(summary["passed"]))
    checks.log_metric("failed", float(summary["failed"]))
    checks.log_metric("rows", float(summary["rows"]))
    checks.log_metric("columns", float(summary["columns"]))


# ============================================================
# 2. PREPARATION DES DONNEES
# ============================================================

@dsl.component(base_image=IMAGE)
def prepare_data(
    X_train: Output[Dataset],
    X_test: Output[Dataset],
    y_train: Output[Dataset],
    y_test: Output[Dataset],
):
    import shutil
    import subprocess
    from pathlib import Path

    work = Path("/tmp/prepare-work")
    work.mkdir(parents=True, exist_ok=True)

    shutil.copytree("/app/src", work / "src", dirs_exist_ok=True)

    data_path = work / "data/raw/Sales_MLOps_Synthetic_2020_2022.xlsx"
    data_path.parent.mkdir(parents=True, exist_ok=True)

    shutil.copyfile(
        "/app/data/raw/Sales_MLOps_Synthetic_2020_2022.xlsx",
        data_path,
    )

    subprocess.run(
        ["python", "-m", "src.prepare"],
        cwd=work,
        check=True,
    )

    processed = work / "data/processed"

    for source, output in [
        ("X_train.parquet", X_train),
        ("X_test.parquet", X_test),
        ("y_train.parquet", y_train),
        ("y_test.parquet", y_test),
    ]:
        Path(output.path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(processed / source, output.path)


# ============================================================
# 3. ENTRAINEMENT DU MODELE
# ============================================================

@dsl.component(base_image=IMAGE)
def train_model(
    X_train: Input[Dataset],
    X_test: Input[Dataset],
    y_train: Input[Dataset],
    y_test: Input[Dataset],
    metrics_output: Output[Artifact],
    run_info_output: Output[Artifact],
    model_output: Output[Artifact],
    model_name: str = "gradient_boost",
    n_estimators: int = 50,
    max_depth: int = 2,
    learning_rate: float = 0.1,
):
    import shutil
    import subprocess
    import os
    from pathlib import Path

    work = Path("/tmp/train-work")
    work.mkdir(parents=True, exist_ok=True)

    shutil.copytree("/app/src", work / "src", dirs_exist_ok=True)
    shutil.copy("/app/params.yaml", work / "params.yaml")

    processed = work / "data/processed"
    processed.mkdir(parents=True, exist_ok=True)

    for artifact, filename in [
        (X_train, "X_train.parquet"),
        (X_test, "X_test.parquet"),
        (y_train, "y_train.parquet"),
        (y_test, "y_test.parquet"),
    ]:
        shutil.copyfile(artifact.path, processed / filename)

    os.environ["MLFLOW_TRACKING_URI"] = (
        "http://mlflow.mlflow.svc.cluster.local:5000"
    )

    subprocess.run(
        [
            "python", "-m", "src.train",
            "--model", model_name,
            "--n_estimators", str(n_estimators),
            "--max_depth", str(max_depth),
            "--learning_rate", str(learning_rate),
        ],
        cwd=work,
        check=True,
        env=os.environ.copy(),
    )

    metrics_file = work / "reports/metrics.json"
    run_info_file = work / "reports/mlflow_run.json"

    Path(metrics_output.path).parent.mkdir(parents=True, exist_ok=True)
    Path(run_info_output.path).parent.mkdir(parents=True, exist_ok=True)

    shutil.copyfile(metrics_file, metrics_output.path)
    shutil.copyfile(run_info_file, run_info_output.path)

    model_file = work / "models/sales_model.joblib"
    Path(model_output.path).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(model_file, model_output.path)

    print("Modèle transmis à Kubeflow :", model_output.path)


# ============================================================
# 4. EVALUATION DU MODELE
# ============================================================

@dsl.component(base_image=IMAGE)
def evaluate_model(
    metrics_input: Input[Artifact],
    evaluation_report: Output[Artifact],
    metrics_output: Output[Metrics],
    r2_threshold: float = 0.7,
):
    import json
    import math
    from pathlib import Path

    with open(metrics_input.path, "r") as f:
        results = json.load(f)

    required = ["MAE", "RMSE", "R2"]

    for name in required:
        if name not in results:
            raise ValueError(f"Métrique manquante : {name}")

        value = float(results[name])

        if not math.isfinite(value):
            raise ValueError(f"Métrique invalide : {name}")

        metrics_output.log_metric(name, value)

    passed = float(results["R2"]) >= r2_threshold

    evaluation = {
        "metrics": results,
        "r2_threshold": r2_threshold,
        "promotion_approved": passed,
    }

    Path(evaluation_report.path).parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(evaluation_report.path, "w") as f:
        json.dump(evaluation, f, indent=4)

    print("Résultats de l'évaluation :", results)
    print("Promotion approuvée :", passed)


# ============================================================
# 5. ENREGISTREMENT DANS MLFLOW MODEL REGISTRY
# ============================================================

@dsl.component(base_image=IMAGE)
def register_model(
    run_info_input: Input[Artifact],
    evaluation_report: Input[Artifact],
    model_version_output: Output[Artifact],
):
    import json
    import os
    import mlflow
    from mlflow import MlflowClient
    from pathlib import Path

    mlflow_uri = "http://mlflow.mlflow.svc.cluster.local:5000"

    os.environ["MLFLOW_TRACKING_URI"] = mlflow_uri

    client = MlflowClient(tracking_uri=mlflow_uri)

    with open(run_info_input.path, "r") as f:
        run_info = json.load(f)

    with open(evaluation_report.path, "r") as f:
        evaluation = json.load(f)

    run_id = run_info["run_id"]
    model_name = "sales-forecasting-model"

    # Identifier le run provenant de Kubeflow
    client.set_tag(run_id, "launched_by", "kfp")

    # Enregistrer le modèle dans MLflow Model Registry
    model_uri = f"runs:/{run_id}/sales_model"

    registered_model = mlflow.register_model(
        model_uri=model_uri,
        name=model_name,
    )

    version = str(registered_model.version)

    # Alias challenger : nouvelle version
    client.set_registered_model_alias(
        model_name,
        "challenger",
        version,
    )

    # Alias champion si le R2 atteint le seuil
    if evaluation["promotion_approved"]:
        client.set_registered_model_alias(
            model_name,
            "champion",
            version,
        )
        print(f"Version {version} promue champion.")
    else:
        print("Modèle non promu : le seuil R2 n'est pas atteint.")

    output = {
        "model_name": model_name,
        "version": version,
        "run_id": run_id,
        "promotion_approved": evaluation["promotion_approved"],
    }

    Path(model_version_output.path).parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(model_version_output.path, "w") as f:
        json.dump(output, f, indent=4)

    print(f"Modèle enregistré : {model_name}")
    print(f"Version : {version}")


# ============================================================
# 6. DETECTION DU DATA DRIFT - LAB 3
# ============================================================

@dsl.component(base_image=IMAGE)
def detect_drift(
    reference_data: Input[Dataset],
    current_data: Input[Dataset],
    report: Output[Artifact],
    html: Output[HTML],
    drift_metrics: Output[Metrics],
    ks_alpha: float = 0.05,
    psi_threshold: float = 0.25,
    drift_share: float = 0.10,
    fail_on_drift: bool = False,
):
    """Détection du drift avec KS, PSI et rapport Evidently."""

    import json
    import shutil
    import subprocess
    from pathlib import Path

    work = Path("/tmp/drift-work")
    work.mkdir(parents=True, exist_ok=True)

    ref_path = work / "reference.parquet"
    cur_path = work / "current.parquet"

    shutil.copyfile(reference_data.path, ref_path)
    shutil.copyfile(current_data.path, cur_path)

    args = [
        "python", "-m", "src.detect_drift",
        str(ref_path),
        str(cur_path),
        "--ks-alpha", str(ks_alpha),
        "--psi-threshold", str(psi_threshold),
        "--drift-share", str(drift_share),
    ]

    if not fail_on_drift:
        args.append("--no-fail")

    subprocess.run(args, cwd="/app", check=True)

    report_json = Path("/app/reports/drift.json")
    report_html = Path("/app/reports/drift.html")

    summary = json.loads(report_json.read_text(encoding="utf-8"))

    Path(report.path).parent.mkdir(parents=True, exist_ok=True)
    Path(html.path).parent.mkdir(parents=True, exist_ok=True)

    shutil.copyfile(report_json, report.path)
    shutil.copyfile(report_html, html.path)

    drift_metrics.log_metric("n_columns", float(summary["n_columns"]))
    drift_metrics.log_metric("n_drifted", float(summary["n_drifted"]))
    drift_metrics.log_metric("share_drifted", float(summary["share_drifted"]))
    drift_metrics.log_metric(
        "drift_detected",
        float(summary["drift_detected"]),
    )

    print("Résumé Data Drift :", summary)


# ============================================================
# 7. VALIDATION DU MODELE - LAB 3
# ============================================================

@dsl.component(base_image=IMAGE)
def validate_model(
    model_input: Input[Artifact],
    X_train: Input[Dataset],
    X_test: Input[Dataset],
    y_train: Input[Dataset],
    y_test: Input[Dataset],
    validation_report: Output[Artifact],
    validation_html: Output[HTML],
    validation_metrics: Output[Metrics],
    r2_threshold: float = 0.45,
):
    import json
    import shutil
    import subprocess
    from pathlib import Path

    work = Path("/tmp/model-validation-work")
    work.mkdir(parents=True, exist_ok=True)

    # Copier le code source et les tests
    shutil.copytree("/app/src", work / "src", dirs_exist_ok=True)
    shutil.copytree("/app/tests", work / "tests", dirs_exist_ok=True)

    # Préparer le modèle
    model_dir = work / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(
        model_input.path,
        model_dir / "sales_model.joblib",
    )

    # Préparer les données
    processed = work / "data/processed"
    processed.mkdir(parents=True, exist_ok=True)

    for artifact, filename in [
        (X_train, "X_train.parquet"),
        (X_test, "X_test.parquet"),
        (y_train, "y_train.parquet"),
        (y_test, "y_test.parquet"),
    ]:
        shutil.copyfile(artifact.path, processed / filename)

    # Exécuter le Model Validation Gate
    subprocess.run(
        [
            "python",
            "-m",
            "src.validate_model",
            "--r2-threshold",
            str(r2_threshold),
        ],
        cwd=work,
        check=True,
    )

    # Récupérer les rapports
    report_json = work / "reports/model_validation.json"
    report_html = work / "reports/model_validation.html"

    summary = json.loads(report_json.read_text(encoding="utf-8"))

    Path(validation_report.path).parent.mkdir(
        parents=True, exist_ok=True
    )
    Path(validation_html.path).parent.mkdir(
        parents=True, exist_ok=True
    )

    shutil.copyfile(report_json, validation_report.path)
    shutil.copyfile(report_html, validation_html.path)

    # Publier les métriques dans Kubeflow
    for name, value in summary["metrics"].items():
        validation_metrics.log_metric(name, float(value))

    validation_metrics.log_metric(
        "validation_passed",
        float(summary["passed"]),
    )

    print("Résultat Model Validation Gate :", summary)
