from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models/sales_model.joblib"
TEST_PATH = ROOT / "data/processed/X_test.parquet"

CONFIG = yaml.safe_load(
    (ROOT / "tests/behavior.yaml").read_text(encoding="utf-8")
)

pytestmark = pytest.mark.skipif(
    not MODEL_PATH.exists() or not TEST_PATH.exists(),
    reason="Modèle ou données de test indisponibles",
)

@pytest.fixture(scope="module")
def model_and_data():
    model = joblib.load(MODEL_PATH)
    X = pd.read_parquet(TEST_PATH)
    return model, X

def test_predictions_are_finite(model_and_data):
    model, X = model_and_data
    assert np.isfinite(model.predict(X)).all()

def test_predictions_are_non_negative(model_and_data):
    model, X = model_and_data
    assert (model.predict(X) >= CONFIG["prediction"]["min_value"]).all()

def test_predictions_are_reproducible(model_and_data):
    model, X = model_and_data
    first = model.predict(X)
    second = model.predict(X)
    assert np.allclose(first, second, atol=CONFIG["reproducibility"]["tolerance"])

def test_prediction_shape(model_and_data):
    model, X = model_and_data
    assert len(model.predict(X)) == len(X)
