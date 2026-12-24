from pathlib import Path
import yaml

from kfp import dsl, compiler

from pipelines.components import (
    validate_data,
    prepare_data,
    detect_drift,
    train_model,
    evaluate_model,
    validate_model,
    register_model,
)

PARAMS = yaml.safe_load(
    Path("params.yaml").read_text(encoding="utf-8")
)

DRIFT = PARAMS["drift"]


@dsl.pipeline(
    name="sales-forecasting-pipeline",
    description=(
        "Pipeline MLOps Sales : validation des données, préparation, "
        "détection du drift, entraînement, évaluation et enregistrement."
    ),
)
def sales_pipeline(
    model_name: str = "gradient_boost",
    n_estimators: int = 50,
    max_depth: int = 2,
    learning_rate: float = 0.1,
    r2_threshold: float = 0.45,
    ks_alpha: float = DRIFT["ks_alpha"],
    psi_threshold: float = DRIFT["psi_threshold"],
    drift_share: float = DRIFT["drift_share"],
    fail_on_drift: bool = DRIFT["fail_on_drift"],
):

    # 1. Validation des données - GATE 1
    validation_task = validate_data()
    validation_task.set_caching_options(enable_caching=True)
    validation_task.set_retry(
        num_retries=2,
        backoff_duration="30s",
        backoff_factor=2.0,
        backoff_max_duration="2m",
    )
    validation_task.set_cpu_request("250m")
    validation_task.set_cpu_limit("500m")
    validation_task.set_memory_request("512Mi")
    validation_task.set_memory_limit("1Gi")

    # 2. Préparation des données
    prepare_task = prepare_data()
    prepare_task.after(validation_task)
    prepare_task.set_caching_options(enable_caching=True)
    prepare_task.set_retry(
        num_retries=2,
        backoff_duration="30s",
        backoff_factor=2.0,
        backoff_max_duration="2m",
    )
    prepare_task.set_cpu_request("500m")
    prepare_task.set_cpu_limit("1")
    prepare_task.set_memory_request("1Gi")
    prepare_task.set_memory_limit("2Gi")

    # 3. Détection du Data Drift - GATE 2
    drift_task = detect_drift(
        reference_data=prepare_task.outputs["X_train"],
        current_data=prepare_task.outputs["X_test"],
        ks_alpha=ks_alpha,
        psi_threshold=psi_threshold,
        drift_share=drift_share,
        fail_on_drift=fail_on_drift,
    )
    drift_task.set_caching_options(enable_caching=False)
    drift_task.set_cpu_request("500m")
    drift_task.set_cpu_limit("1")
    drift_task.set_memory_request("1Gi")
    drift_task.set_memory_limit("2Gi")

    # 4. Entraînement du modèle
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
    train_task.after(drift_task)
    train_task.set_caching_options(enable_caching=False)
    train_task.set_cpu_request("500m")
    train_task.set_cpu_limit("1")
    train_task.set_memory_request("1Gi")
    train_task.set_memory_limit("2Gi")

    # 5. Évaluation du modèle
    evaluate_task = evaluate_model(
        metrics_input=train_task.outputs["metrics_output"],
        r2_threshold=r2_threshold,
    )
    evaluate_task.set_caching_options(enable_caching=True)
    evaluate_task.set_cpu_request("250m")
    evaluate_task.set_cpu_limit("500m")
    evaluate_task.set_memory_request("512Mi")
    evaluate_task.set_memory_limit("1Gi")

    # 6. Validation du modèle - GATE 3
    model_validation_task = validate_model(
        model_input=train_task.outputs["model_output"],
        X_train=prepare_task.outputs["X_train"],
        X_test=prepare_task.outputs["X_test"],
        y_train=prepare_task.outputs["y_train"],
        y_test=prepare_task.outputs["y_test"],
        r2_threshold=r2_threshold,
    )
    model_validation_task.after(evaluate_task)
    model_validation_task.set_caching_options(enable_caching=False)
    model_validation_task.set_cpu_request("500m")
    model_validation_task.set_cpu_limit("1")
    model_validation_task.set_memory_request("1Gi")
    model_validation_task.set_memory_limit("2Gi")

    # 7. Enregistrement dans MLflow uniquement après validation
    register_task = register_model(
        run_info_input=train_task.outputs["run_info_output"],
        evaluation_report=evaluate_task.outputs["evaluation_report"],
    )
    register_task.after(evaluate_task, model_validation_task)
    register_task.set_caching_options(enable_caching=False)
    register_task.set_cpu_request("250m")
    register_task.set_cpu_limit("500m")
    register_task.set_memory_request("512Mi")
    register_task.set_memory_limit("1Gi")


if __name__ == "__main__":
    compiler.Compiler().compile(
        pipeline_func=sales_pipeline,
        package_path="sales_pipeline.yaml",
    )
    print("Pipeline compilé avec succès !")
