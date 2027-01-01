# Sales MLOps Monitoring Runbook

## Drift detection
1. Evidently compares X_train.parquet with X_test.parquet.
2. The drift result is published to Prometheus Pushgateway.
3. PrometheusRule raises SalesDataDriftDetected when drift is detected.

## Response
1. Check the Evidently HTML report in reports/drift.
2. Compare feature distributions and data quality.
3. Create a retraining candidate using the latest approved dataset.
4. Run model validation and tests.
5. Do not promote automatically to production.

## Recovery
If the candidate fails validation, retain the current production model.
