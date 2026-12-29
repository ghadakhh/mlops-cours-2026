"""Charge les observations de test pour l'API Sales Forecasting."""

from pathlib import Path
import math

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]

with (ROOT / "sales_dataset.yaml").open(encoding="utf-8") as f:
    CONFIG = yaml.safe_load(f)

FEATURES = CONFIG["model"]["features"]
TARGET = CONFIG["target"]["column"]


def load_rows() -> list[dict]:
    """Retourne les lignes de test avec uniquement les features du modèle."""
    path = ROOT / "data/processed/X_test.parquet"
    df = pd.read_parquet(path)

    missing = [feature for feature in FEATURES if feature not in df.columns]
    if missing:
        raise ValueError(f"Features absentes de X_test.parquet : {missing}")

    rows = []
    for index, row in df[FEATURES].iterrows():
        record = {}

        for feature in FEATURES:
            value = row[feature]

            if pd.isna(value):
                raise ValueError(f"Valeur manquante : {feature}, ligne {index}")

            if isinstance(value, (bool, np.bool_)):
                value = int(value)
            elif isinstance(value, np.integer):
                value = int(value)
            elif isinstance(value, np.floating):
                value = float(value)

            if not isinstance(value, (int, float)):
                raise TypeError(f"Valeur non numérique : {feature}={value!r}")

            if not math.isfinite(float(value)):
                raise ValueError(f"Valeur non finie : {feature}={value!r}")

            record[feature] = value

        rows.append(record)

    if not rows:
        raise ValueError("Aucune ligne disponible dans X_test.parquet.")

    return rows


def v1_body(rows: list[dict]) -> dict:
    """Format attendu par POST /predict."""
    return {"instances": rows}
