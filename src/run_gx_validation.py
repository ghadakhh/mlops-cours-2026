import html
import json
import sys
from pathlib import Path

import great_expectations as gx
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATASET = (
    Path(sys.argv[1])
    if len(sys.argv) > 1
    else ROOT / "data/raw/Sales_MLOps_Synthetic_2020_2022.xlsx"
)

REPORT = ROOT / "reports/gx_validation.json"
REPORT_HTML = ROOT / "reports/gx_validation.html"

SOURCE_NAME = "sales_pandas"
ASSET_NAME = "sales_dataframe"
BATCH_NAME = "sales_full"
VALIDATION_NAME = "sales_contract_validation"


def to_dict(value):
    if isinstance(value, dict):
        return value
    if hasattr(value, "to_json_dict"):
        return value.to_json_dict()
    if hasattr(value, "model_dump"):
        return value.model_dump()
    return {}


def create_html(results, summary):
    rows = []

    for item in sorted(results, key=lambda x: x.success):
        config = to_dict(item.expectation_config)
        details = to_dict(item.result)
        kwargs = config.get("kwargs", {})

        expectation = config.get("type", "Expectation")
        column = kwargs.get("column", "Table")

        expected = {
            key: value
            for key, value in kwargs.items()
            if key not in ("batch_id", "column")
        }

        observed = details.get("observed_value", details)

        status = "PASS" if item.success else "FAIL"
        css_class = "pass" if item.success else "fail"

        rows.append(
            f"<tr class='{css_class}'>"
            f"<td>{html.escape(str(column))}</td>"
            f"<td>{html.escape(str(expectation))}</td>"
            f"<td><pre>{html.escape(str(expected))}</pre></td>"
            f"<td><pre>{html.escape(str(observed))}</pre></td>"
            f"<td><strong>{status}</strong></td>"
            "</tr>"
        )

    status = "VALIDATION REUSSIE" if summary["success"] else "VALIDATION ECHOUEE"

    document = f"""<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="UTF-8">
<title>Rapport Great Expectations - Sales</title>
<style>
body {{ font-family: Arial, sans-serif; margin: 35px; color: #222; }}
h1 {{ margin-bottom: 8px; }}
.summary {{ display: flex; gap: 25px; margin: 25px 0; flex-wrap: wrap; }}
.card {{ padding: 16px; background: #f3f4f6; border-radius: 8px; }}
table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
th, td {{ border: 1px solid #ddd; padding: 10px; text-align: left; }}
th {{ background: #eee; }}
.pass {{ background: #f0fff4; }}
.fail {{ background: #fff0f0; }}
pre {{ white-space: pre-wrap; overflow-wrap: anywhere; }}
</style>
</head>
<body>
<h1>Rapport de validation des données Sales</h1>
<p><strong>Statut :</strong> {status}</p>

<div class="summary">
<div class="card">Lignes : <strong>{summary["rows"]}</strong></div>
<div class="card">Colonnes : <strong>{summary["columns"]}</strong></div>
<div class="card">Contrôles : <strong>{summary["total_expectations"]}</strong></div>
<div class="card">Réussis : <strong>{summary["passed"]}</strong></div>
<div class="card">Échoués : <strong>{summary["failed"]}</strong></div>
</div>

<h2>Détail des attentes</h2>
<table>
<thead>
<tr>
<th>Colonne</th>
<th>Contrôle</th>
<th>Valeur attendue</th>
<th>Valeur observée</th>
<th>Statut</th>
</tr>
</thead>
<tbody>
{''.join(rows)}
</tbody>
</table>
</body>
</html>
"""

    REPORT_HTML.parent.mkdir(parents=True, exist_ok=True)
    REPORT_HTML.write_text(document, encoding="utf-8")


def main():
    print(f"Chargement du dataset : {DATASET}")
    df = pd.read_excel(DATASET)

    print(f"Dataset chargé : {len(df)} lignes, {len(df.columns)} colonnes")

    context = gx.get_context(
        mode="file",
        project_root_dir=str(ROOT),
    )

    try:
        data_source = context.data_sources.get(SOURCE_NAME)
    except Exception:
        data_source = context.data_sources.add_pandas(name=SOURCE_NAME)

    try:
        asset = data_source.get_asset(ASSET_NAME)
    except Exception:
        asset = data_source.add_dataframe_asset(name=ASSET_NAME)

    try:
        batch_definition = asset.get_batch_definition(BATCH_NAME)
    except Exception:
        batch_definition = asset.add_batch_definition_whole_dataframe(
            name=BATCH_NAME
        )

    suite = context.suites.get("sales_contract")

    validation_definition = context.validation_definitions.add_or_update(
        gx.ValidationDefinition(
            name=VALIDATION_NAME,
            data=batch_definition,
            suite=suite,
        )
    )

    print("\nExécution des contrôles Great Expectations...")

    result = validation_definition.run(
        batch_parameters={"dataframe": df},
        result_format={"result_format": "SUMMARY"},
    )

    failed = [item for item in result.results if not item.success]

    summary = {
        "success": bool(result.success),
        "rows": len(df),
        "columns": len(df.columns),
        "total_expectations": len(result.results),
        "passed": len(result.results) - len(failed),
        "failed": len(failed),
        "failed_expectations": [
            str(item.expectation_config) for item in failed
        ],
    }

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(
        json.dumps(summary, indent=4, ensure_ascii=False),
        encoding="utf-8",
    )

    create_html(result.results, summary)

    print("\n===== RESULTAT GREAT EXPECTATIONS =====")
    print(json.dumps(summary, indent=4, ensure_ascii=False))
    print(f"\nRapport HTML : {REPORT_HTML}")

    if result.success:
        print("\nGATE 1 : VALIDATION REUSSIE")
        return 0

    print("\nGATE 1 : VALIDATION ECHOUEE")
    return 1


if __name__ == "__main__":
    sys.exit(main())
