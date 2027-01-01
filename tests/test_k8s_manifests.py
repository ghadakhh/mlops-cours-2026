from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
K8S = ROOT / "k8s"


def read_yaml(path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def test_base_inferenceservice_configuration():
    manifest = read_yaml(K8S / "base" / "isvc.yaml")

    assert manifest["kind"] == "InferenceService"
    assert manifest["metadata"]["name"] == "sales-model"
    assert manifest["spec"]["predictor"]["containers"][0]["image"] == ("sales-forecasting-api")


def test_staging_overlay_configuration():
    overlay = read_yaml(K8S / "overlays" / "staging" / "kustomization.yaml")

    assert overlay["namespace"] == "sales-staging"
    assert overlay["images"][0]["name"] == "sales-forecasting-api"
    assert overlay["images"][0]["newName"] == "localhost:5001/sales-forecasting-api"
    assert overlay["images"][0]["newTag"] == "2.2-local"

    assert overlay["patches"][0]["target"]["name"] == "sales-model"
    patch = overlay["patches"][0]["patch"]
    assert "/spec/predictor/minReplicas" in patch
    assert "/spec/predictor/maxReplicas" in patch


def test_production_overlay_configuration():
    overlay = read_yaml(K8S / "overlays" / "prod" / "kustomization.yaml")

    assert overlay["namespace"] == "sales"
    assert overlay["images"][0]["newName"] == ("localhost:5001/sales-forecasting-api")
    assert any(patch["path"] == "canary.yaml" for patch in overlay["patches"])


def test_production_canary_configuration():
    canary = read_yaml(K8S / "overlays" / "prod" / "canary.yaml")

    assert canary["kind"] == "InferenceService"
    assert canary["metadata"]["name"] == "sales-model"
    percent = canary["spec"]["predictor"]["canaryTrafficPercent"]
    assert isinstance(percent, int)
    assert 0 <= percent <= 100


def test_argocd_applications_use_real_repository():
    path = K8S / "argocd-app.yaml"
    applications = list(yaml.safe_load_all(path.read_text(encoding="utf-8")))

    assert len(applications) == 2
    by_name = {app["metadata"]["name"]: app for app in applications}

    assert set(by_name) == {"sales-staging", "sales-prod"}

    for app in applications:
        assert app["spec"]["source"]["repoURL"] == (
            "https://github.com/ghadakhh/mlops-cours-2026.git"
        )
        assert app["spec"]["source"]["targetRevision"] == "main"

    assert by_name["sales-staging"]["spec"]["source"]["path"] == ("k8s/overlays/staging")
    assert by_name["sales-prod"]["spec"]["source"]["path"] == ("k8s/overlays/prod")
