import json
import sys
from pathlib import Path

import pandas as pd

RAW = Path("data/raw/Sales_MLOps_Synthetic_2020_2022.xlsx")
REPORT = Path("reports/validation.json")

REQUIRED_COLUMNS = ["Order Date", "Daily_Sales"]


def main():
    checks = {}

    # Vérifier l'existence du fichier
    checks["fichier_existant"] = RAW.is_file()

    if not checks["fichier_existant"]:
        print("Erreur : fichier Excel introuvable.")
        return 1

    # Charger les données
    df = pd.read_excel(RAW)

    checks["table_non_vide"] = len(df) > 0
    checks["colonnes_requises_presentes"] = all(
        col in df.columns for col in REQUIRED_COLUMNS
    )

    if not checks["colonnes_requises_presentes"]:
        print("Erreur : colonnes requises absentes.")
        return 1

    # Vérifier les valeurs manquantes
    checks["dates_sans_valeurs_manquantes"] = bool(
        df["Order Date"].notna().all()
    )
    checks["ventes_sans_valeurs_manquantes"] = bool(
        df["Daily_Sales"].notna().all()
    )

    # Vérifier les types et la validité
    dates = pd.to_datetime(df["Order Date"], errors="coerce")
    ventes = pd.to_numeric(df["Daily_Sales"], errors="coerce")

    checks["dates_valides"] = bool(dates.notna().all())
    checks["ventes_numeriques"] = bool(ventes.notna().all())
    checks["ventes_non_negatives"] = bool(
        ventes.notna().all() and (ventes >= 0).all()
    )

    failed = [name for name, result in checks.items() if not result]

    summary = {
        "success": len(failed) == 0,
        "rows": len(df),
        "columns": len(df.columns),
        "n_checks": len(checks),
        "n_failed": len(failed),
        "failed": failed,
        "checks": checks,
    }

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(
        json.dumps(summary, indent=4, ensure_ascii=False),
        encoding="utf-8",
    )

    print(json.dumps(summary, indent=4, ensure_ascii=False))

    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
