"""Analyse Canary Sales en lecture seule : aucune modification du cluster."""

import json
from datetime import UTC, datetime
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
PROMETHEUS = "http://localhost:9090"
NAMESPACE = "sales"
WINDOW = "5m"


def query(prom, expression):
    response = prom.get("/api/v1/query", params={"query": expression})
    response.raise_for_status()
    return response.json()["data"]["result"]


def main():
    with httpx.Client(base_url=PROMETHEUS, timeout=15) as prom:
        available = query(prom, f'up{{namespace="{NAMESPACE}"}}')
        revisions = sorted(
            {
                item["metric"].get("revision", "")
                for item in available
                if item["metric"].get("revision") and float(item["value"][1]) == 1
            }
        )

        if len(revisions) < 2:
            decision = "WAIT"
            message = (
                "Deux révisions actives et observables sont nécessaires "
                "pour comparer stable et canary."
            )
            stats = {}
        else:
            stable, canary = revisions[-2], revisions[-1]
            stats = {}

            for revision in (stable, canary):
                selector = f'namespace="{NAMESPACE}",revision="{revision}"'
                predictions = query(
                    prom, f"sum(increase(ml_predictions_total{{{selector}}}[{WINDOW}]))"
                )
                latency = query(
                    prom,
                    "histogram_quantile(0.95, "
                    "sum by (le) (rate(ml_inference_latency_seconds_bucket"
                    f"{{{selector}}}[{WINDOW}])))",
                )
                stats[revision] = {
                    "predictions": (float(predictions[0]["value"][1]) if predictions else 0),
                    "p95_seconds": (float(latency[0]["value"][1]) if latency else None),
                }

            s, c = stats[stable], stats[canary]
            if min(s["predictions"], c["predictions"]) < 10:
                decision = "WAIT"
                message = "Volume de trafic insuffisant sur les deux révisions."
            elif s["p95_seconds"] is None or c["p95_seconds"] is None:
                decision = "WAIT"
                message = "Mesures de latence indisponibles."
            elif c["p95_seconds"] > 1.0 or c["p95_seconds"] > max(
                s["p95_seconds"] * 1.5,
                s["p95_seconds"] + 0.025,
            ):
                decision = "ROLLBACK_RECOMMENDED"
                message = "La latence du canary dépasse les seuils."
            else:
                decision = "CONTINUE_RECOMMENDED"
                message = "Les contrôles disponibles sont satisfaisants."

    result = {
        "timestamp": datetime.now(UTC).isoformat(),
        "namespace": NAMESPACE,
        "window": WINDOW,
        "decision": decision,
        "message": message,
        "stats": stats,
        "production_modified": False,
    }

    output = ROOT / "reports/m7/canary-analysis.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    print(f"Rapport : {output}")


if __name__ == "__main__":
    main()
