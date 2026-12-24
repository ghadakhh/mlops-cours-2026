import argparse
import json
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from evidently import Report, Dataset, DataDefinition, Regression
from evidently.presets import RegressionPreset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--r2-threshold", type=float, default=0.45)
    args = parser.parse_args()

    root = Path.cwd()
    model_path = root / "models/sales_model.joblib"
    processed = root / "data/processed"
    reports = root / "reports"
    reports.mkdir(parents=True, exist_ok=True)

    # 1. Charger le modèle et les données
    model = joblib.load(model_path)

    X_train = pd.read_parquet(processed / "X_train.parquet")
    X_test = pd.read_parquet(processed / "X_test.parquet")
    y_train = pd.read_parquet(processed / "y_train.parquet").squeeze()
    y_test = pd.read_parquet(processed / "y_test.parquet").squeeze()

    # 2. Effectuer les prédictions
    pred_train = model.predict(X_train)
    pred_test = model.predict(X_test)

    # 3. Calculer les métriques
    metrics = {
        "MAE": float(mean_absolute_error(y_test, pred_test)),
        "RMSE": float(mean_squared_error(y_test, pred_test) ** 0.5),
        "R2": float(r2_score(y_test, pred_test)),
        "Train_R2": float(r2_score(y_train, pred_train)),
    }

    # 4. Contrôles comportementaux
    checks = {
        "predictions_finite": bool(np.isfinite(pred_test).all()),
        "predictions_non_negative": bool((pred_test >= 0).all()),
        "prediction_shape": bool(len(pred_test) == len(y_test)),
        "r2_threshold": bool(metrics["R2"] >= args.r2_threshold),
    }

    # 5. Générer le rapport Evidently de régression
    evaluation_data = pd.DataFrame({
        "target": y_test.to_numpy(),
        "prediction": pred_test,
    })

    definition = DataDefinition(
        regression=[
            Regression(
                target="target",
                prediction="prediction",
            )
        ]
    )

    dataset = Dataset.from_pandas(
        evaluation_data,
        data_definition=definition,
    )

    report = Report(metrics=[RegressionPreset()])
    snapshot = report.run(current_data=dataset)

    snapshot.save_html(str(reports / "model_validation.html"))

    # 6. Sauvegarder le résumé JSON
    result = {
        "metrics": metrics,
        "r2_threshold": args.r2_threshold,
        "checks": checks,
        "passed": all(checks.values()),
    }

    (reports / "model_validation.json").write_text(
        json.dumps(result, indent=4),
        encoding="utf-8",
    )

    print("Métriques :", metrics)
    print("Contrôles :", checks)

    # 7. Exécuter les tests comportementaux pytest
    test_result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-v",
            "tests/test_model_behavior.py",
        ],
        cwd=root,
    )

    if test_result.returncode != 0:
        raise RuntimeError("Les tests comportementaux pytest ont échoué.")

    if not result["passed"]:
        raise RuntimeError("Le Model Validation Gate a échoué.")

    print("MODEL VALIDATION GATE : PASSED")


if __name__ == "__main__":
    main()
