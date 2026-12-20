from kfp import dsl, compiler

from pipelines.components import (
    validate_data,
    prepare_data,
    train_model,
    evaluate_model,
    register_model,
)


@dsl.pipeline(
    name="sales-forecasting-pipeline",
    description=(
        "Pipeline MLOps de validation, préparation, entraînement, "
        "évaluation et enregistrement du modèle de ventes."
    ),
)
def sales_pipeline(
    model_name: str = "gradient_boost",
    n_estimators: int = 50,
    max_depth: int = 2,
    learning_rate: float = 0.1,
    r2_threshold: float = 0.7,
):

    # 1. Validation des données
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

    # 3. Entraînement du modèle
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
    train_task.set_cpu_request("500m")
    train_task.set_cpu_limit("1")
    train_task.set_memory_request("1Gi")
    train_task.set_memory_limit("2Gi")

    # 4. Évaluation du modèle
    evaluate_task = evaluate_model(
        metrics_input=train_task.outputs["metrics_output"],
        r2_threshold=r2_threshold,
    )
    evaluate_task.set_caching_options(enable_caching=True)
    evaluate_task.set_cpu_request("250m")
    evaluate_task.set_cpu_limit("500m")
    evaluate_task.set_memory_request("512Mi")
    evaluate_task.set_memory_limit("1Gi")

    # 5. Enregistrement dans MLflow
    register_task = register_model(
        run_info_input=train_task.outputs["run_info_output"],
        evaluation_report=evaluate_task.outputs["evaluation_report"],
    )
    register_task.after(evaluate_task)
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
