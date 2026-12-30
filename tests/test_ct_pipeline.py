from pathlib import Path

import yaml


def load_pipeline():
    pipeline_file = Path("ct_pipeline.yaml")
    assert pipeline_file.exists()

    return yaml.safe_load(pipeline_file.read_text(encoding="utf-8"))


def test_ct_pipeline_has_seven_tasks():
    pipeline = load_pipeline()
    tasks = pipeline["root"]["dag"]["tasks"]

    assert len(tasks) == 7


def test_ct_pipeline_has_required_components():
    pipeline = load_pipeline()
    components = pipeline["components"]

    required = {
        "comp-ingest-ct-data",
        "comp-validate-ct-data",
        "comp-prepare-ct-data",
        "comp-register-challenger",
        "comp-promotion-gate",
    }

    assert required.issubset(components)


def test_ct_data_flows_from_ingestion():
    pipeline = load_pipeline()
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


def test_ct_pipeline_contains_promotion_gate():
    pipeline = load_pipeline()
    tasks = pipeline["root"]["dag"]["tasks"]

    assert "promotion-gate" in tasks
    assert "register-challenger" in tasks["promotion-gate"]["dependentTasks"]
