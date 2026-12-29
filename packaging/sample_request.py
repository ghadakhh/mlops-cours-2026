"""Generate prediction requests from the real test dataset."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]

parser = argparse.ArgumentParser()
parser.add_argument("-n", type=int, default=1)
args = parser.parse_args()

if args.n < 1:
    parser.error("-n must be at least 1")

with (ROOT / "sales_dataset.yaml").open(encoding="utf-8") as f:
    config = yaml.safe_load(f)

features = config["model"]["features"]

df = pd.read_parquet(ROOT / "data/processed/X_test.parquet")

if not set(features).issubset(df.columns):
    raise ValueError("Missing model features in X_test.parquet.")

rows = df[features].head(args.n)

if len(rows) < args.n:
    raise ValueError(
        f"Requested {args.n} rows but only {len(rows)} are available."
    )

records = []

for _, row in rows.iterrows():
    record = {}

    for column in features:
        value = row[column]

        if pd.isna(value):
            raise ValueError(f"Missing value in feature {column}.")

        if isinstance(value, np.integer):
            value = int(value)
        elif isinstance(value, np.floating):
            value = float(value)

        record[column] = value

    records.append(record)

print(json.dumps(
    {"instances": records},
    indent=2,
    ensure_ascii=False,
))
