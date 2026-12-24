import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


REPORT_DIR = Path("reports")
REPORT_JSON = REPORT_DIR / "drift.json"
REPORT_HTML = REPORT_DIR / "drift.html"


def calculate_psi(reference, current, bins=10):
    reference = pd.to_numeric(reference).dropna()
    current = pd.to_numeric(current).dropna()

    edges = np.unique(
        np.quantile(reference, np.linspace(0, 1, bins + 1))
    )

    if len(edges) < 2:
        return 0.0

    edges[0], edges[-1] = -np.inf, np.inf

    ref_dist = np.histogram(reference, edges)[0] / len(reference)
    cur_dist = np.histogram(current, edges)[0] / len(current)

    ref_dist = np.clip(ref_dist, 1e-4, None)
    cur_dist = np.clip(cur_dist, 1e-4, None)

    return float(np.sum(
        (cur_dist - ref_dist) * np.log(cur_dist / ref_dist)
    ))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("reference")
    parser.add_argument("current")
    parser.add_argument("--ks-alpha", type=float, default=0.05)
    parser.add_argument("--psi-threshold", type=float, default=0.25)
    parser.add_argument("--drift-share", type=float, default=0.10)
    parser.add_argument("--no-fail", action="store_true")
    args = parser.parse_args()

    reference = pd.read_parquet(args.reference)
    current = pd.read_parquet(args.current)

    columns = reference.select_dtypes(include="number").columns
    results = []

    for col in columns:
        ref = reference[col].dropna()
        cur = current[col].dropna()

        if ref.empty or cur.empty:
            continue

        p_value = float(ks_2samp(ref, cur).pvalue)
        psi = calculate_psi(ref, cur)

        drifted = (
            p_value < args.ks_alpha
            and psi >= args.psi_threshold
        )

        results.append({
            "column": col,
            "p_value": p_value,
            "psi": psi,
            "drift": drifted,
        })

    n_drifted = sum(r["drift"] for r in results)
    share = n_drifted / len(results) if results else 0

    summary = {
        "n_columns": len(results),
        "n_drifted": n_drifted,
        "share_drifted": share,
        "drift_detected": share >= args.drift_share,
        "columns": results,
    }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    # Rapport HTML Evidently
    from evidently import Dataset, DataDefinition, Report
    from evidently.presets import DataDriftPreset

    numeric_columns = list(columns)

    definition = DataDefinition(
        numerical_columns=numeric_columns
    )

    report = Report([
        DataDriftPreset(columns=numeric_columns)
    ])

    snapshot = report.run(
        Dataset.from_pandas(current[numeric_columns],
                            data_definition=definition),
        Dataset.from_pandas(reference[numeric_columns],
                            data_definition=definition),
    )

    snapshot.save_html(str(REPORT_HTML))

    print(json.dumps(summary, indent=2))

    if summary["drift_detected"] and not args.no_fail:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
