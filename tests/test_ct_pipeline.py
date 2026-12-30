import yaml
from kfp import compiler

from pipelines.ct_pipeline import ct_pipeline


def load_pipeline(tmp_path):
    pipeline_file = tmp_path / "ct_pipeline.yaml"
    compiler.Compiler().compile(
        pipeline_func=ct_pipeline,
        package_path=str(pipeline_file),
    )
    return yaml.safe_load(pipeline_file.read_text(encoding="utf-8"))


def test_ct_pipeline_has_seven_tasks(tmp_path):
    pipeline = load_pipeline(tmp_path)
    tasks = pipeline["root"]["dag"]["tasks"]

    assert len(tasks) == 7


def test_ct_pipeline_has_required_components(tmp_path):
    pipeline = load_pipeline(tmp_path)
    components = pipeline["components"]

    required = {
        "comp-ingest-ct-data",
        "comp-validate-ct-data",
        "comp-prepare-ct-data",
        "comp-register-challenger",
        "comp-promotion-gate",
    }

    assert required.issubset(components)


def test_ct_data_flows_from_ingestion(tmp_path):
    pipeline = load_pipeline(tmp_path)
    tasks = pipeline["root"]["dag"]["tasks"]

    validation = tasks["validate-ct-data"]
    preparation = tasks["prepare-ct-data"]

    assert (
        validation["inputs"]["artifacts"]["raw_data"]["taskOutputArtifact"]["producerTask"]
        == "ingest-ct-data"
    )
    assert (
        preparation["inputs"]["artifacts"]["raw_data"]["taskOutputArtifact"]["producerTask"]
        == "ingest-ct-data"
    )


def test_ct_pipeline_contains_promotion_gate(tmp_path):
    pipeline = load_pipeline(tmp_path)
    tasks = pipeline["root"]["dag"]["tasks"]

    assert "promotion-gate" in tasks
    assert "register-challenger" in tasks["promotion-gate"]["dependentTasks"]
