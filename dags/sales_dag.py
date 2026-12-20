from datetime import UTC, datetime, timedelta

from airflow.sdk import DAG
from airflow.providers.cncf.kubernetes.operators.pod import KubernetesPodOperator
from kubernetes.client import models as k8s


IMAGE = "localhost:5001/sales-pipeline:1.0.1"

ENV = {
    "AIRFLOW_RUN_PREFIX": "airflow-sales/{{ run_id }}",
    "S3_BUCKET": "sales-data",
    "AWS_ENDPOINT_URL": "http://s3.storage:8333",
    "AWS_DEFAULT_REGION": "us-east-1",
    "MLFLOW_TRACKING_URI": "http://mlflow.mlflow.svc.cluster.local:5000",
}

S3_SECRET = k8s.V1EnvFromSource(
    secret_ref=k8s.V1SecretEnvSource(name="s3-credentials")
)


def sales_task(
    task_id,
    arguments,
    memory="1Gi",
    cpu="500m",
    retries=0,
):
    return KubernetesPodOperator(
        task_id=task_id,
        name=f"sales-{task_id}",
        namespace="airflow",
        image=IMAGE,
        image_pull_policy="IfNotPresent",
        cmds=["python", "-m", "pipelines.airflow_stage"],
        arguments=arguments,
        env_vars=ENV,
        env_from=[S3_SECRET],
        container_resources=k8s.V1ResourceRequirements(
            requests={
                "cpu": "250m",
                "memory": "512Mi",
            },
            limits={
                "cpu": cpu,
                "memory": memory,
            },
        ),
        retries=retries,
        do_xcom_push=False,
        get_logs=True,
        on_finish_action="delete_succeeded_pod",
    )


with DAG(
    dag_id="sales_dag",
    description="Pipeline MLOps de prévision des ventes avec Airflow",
    schedule=None,
    start_date=datetime(2026, 1, 1, tzinfo=UTC),
    catchup=False,
    max_active_runs=1,
    default_args={
        "owner": "mlops-student",
        "retry_delay": timedelta(seconds=30),
    },
    tags=["mlops", "sales", "lab2"],
) as dag:

    validate = sales_task(
        "validate",
        ["validate"],
        memory="1Gi",
        retries=1,
    )

    prepare = sales_task(
        "prepare",
        ["prepare"],
        memory="2Gi",
        retries=2,
    )

    train = sales_task(
        "train",
        [
            "train",
            "--model", "gradient_boost",
            "--n_estimators", "50",
            "--max_depth", "2",
            "--learning_rate", "0.1",
        ],
        memory="2Gi",
        cpu="1",
    )

    evaluate = sales_task(
        "evaluate",
        ["evaluate", "--r2_threshold", "0.7"],
        memory="1Gi",
    )

    register = sales_task(
        "register",
        ["register"],
        memory="1Gi",
    )

    validate >> prepare >> train >> evaluate >> register
