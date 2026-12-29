import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

RUNS = [
    ("100 utilisateurs", "reports/m5/run_100_stats.csv"),
    ("500 utilisateurs (4 workers)", "reports/m5/run_500_mp_stats.csv"),
    ("1000 utilisateurs (4 workers)", "reports/m5/run_1000_mp_stats.csv"),
]

headers = ["Test", "Requêtes", "RPS", "P50 (ms)", "P95 (ms)", "P99 (ms)", "Erreurs (%)"]
lines = [
    "| " + " | ".join(headers) + " |",
    "| " + " | ".join(["---"] * len(headers)) + " |",
]

for label, filename in RUNS:
    path = ROOT / filename
    if not path.exists():
        raise SystemExit(f"Rapport manquant : {filename}")

    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    row = next((r for r in rows if r.get("Type") == "POST"), None)
    if row is None:
        raise SystemExit(f"Aucune requête POST dans {filename}")

    total = int(row["Request Count"])
    failures = int(row["Failure Count"])
    error_rate = 100 * failures / total if total else 0

    values = [
        label,
        str(total),
        f'{float(row["Requests/s"]):.1f}',
        f'{float(row["50%"]):.0f}',
        f'{float(row["95%"]):.0f}',
        f'{float(row["99%"]):.0f}',
        f"{error_rate:.2f}",
    ]
    lines.append("| " + " | ".join(values) + " |")

report = "\n".join(lines)
print(report)

output = ROOT / "reports/m5/benchmark_summary.md"
output.write_text("# Benchmark Locust — Lab 5\n\n" + report + "\n", encoding="utf-8")
print(f"\nRapport enregistré : {output.relative_to(ROOT)}")
