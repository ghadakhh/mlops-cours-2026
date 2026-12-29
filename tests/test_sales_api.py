import importlib.util
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
API_PATH = ROOT / "packaging" / "app" / "serve.py"


@pytest.fixture(scope="module")
def sales_api():
    os.environ["DATASET_CONFIG"] = str(ROOT / "sales_dataset.yaml")
    os.environ["MODEL_PATH"] = str(ROOT / "packaging" / "model" / "model.onnx")
    os.environ["APP_VERSION"] = "m6-test"

    spec = importlib.util.spec_from_file_location("sales_serve_test", API_PATH)
    assert spec is not None and spec.loader is not None

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module, TestClient(module.app)


def test_health_endpoint(sales_api):
    _, client = sales_api
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["model_loaded"] is True


def test_metadata_endpoint(sales_api):
    module, client = sales_api
    response = client.get("/metadata")

    assert response.status_code == 200
    body = response.json()
    assert body["problem_type"] == "regression"
    assert body["target"] == "Daily_Sales"
    assert body["features"] == module.FEATURES


def test_version_endpoint(sales_api):
    _, client = sales_api
    response = client.get("/version")

    assert response.status_code == 200
    assert response.json()["version"] == "m6-test"
    assert response.json()["model_version"]


def test_prediction_returns_finite_sales(sales_api):
    module, client = sales_api
    instance = {feature: 1.0 for feature in module.FEATURES}

    response = client.post("/predict", json={"instances": [instance]})

    assert response.status_code == 200
    body = response.json()
    assert body["target"] == "Daily_Sales"
    assert len(body["predictions"]) == 1
    assert isinstance(body["predictions"][0]["predicted_sales"], (int, float))
    assert abs(body["predictions"][0]["predicted_sales"]) < float("inf")


def test_prediction_rejects_boolean_feature(sales_api):
    module, client = sales_api
    instance = {feature: 1.0 for feature in module.FEATURES}
    instance[module.FEATURES[0]] = True

    response = client.post("/predict", json={"instances": [instance]})

    assert response.status_code == 422


def test_prediction_rejects_missing_feature(sales_api):
    module, client = sales_api
    instance = {feature: 1.0 for feature in module.FEATURES}
    instance.pop(module.FEATURES[0])

    response = client.post("/predict", json={"instances": [instance]})

    assert response.status_code == 422


def test_prediction_rejects_extra_feature(sales_api):
    module, client = sales_api
    instance = {feature: 1.0 for feature in module.FEATURES}
    instance["unexpected_feature"] = 1.0

    response = client.post("/predict", json={"instances": [instance]})

    assert response.status_code == 422
