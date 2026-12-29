"""BentoML service for sales forecasting regression."""

import math
from typing import Annotated

import bentoml
import numpy as np
import pandas as pd
from pydantic import ConfigDict, Field, StrictFloat, StrictInt, create_model


MODEL_TAG = "sales_forecasting_model:latest"

MODEL_INFO = bentoml.models.get(MODEL_TAG)
META = MODEL_INFO.info.metadata

FEATURES = META["features"]
TARGET = META["target"]
MODEL_VERSION = str(META["model_version"])
MODEL_NAME = META["model_name"]

# Strict types reject strings and booleans.
Numeric = StrictInt | StrictFloat

Instance = create_model(
    "Instance",
    __config__=ConfigDict(extra="forbid"),
    **{feature: (Numeric, ...) for feature in FEATURES},
)


@bentoml.service(
    name="sales_forecasting_bento",
    resources={"cpu": "1"},
    traffic={"timeout": 10},
)
class SalesForecastingBento:

    bento_model = bentoml.models.BentoModel(MODEL_TAG)

    def __init__(self) -> None:
        self.model = bentoml.sklearn.load_model(self.bento_model)

    @bentoml.api
    def predict(
        self,
        instances: Annotated[
            list[Instance],
            Field(min_length=1, max_length=1000),
        ],
    ) -> dict:

        rows = [instance.model_dump() for instance in instances]

        for row in rows:
            for feature in FEATURES:
                value = row[feature]
                if isinstance(value, bool) or not math.isfinite(float(value)):
                    raise ValueError(f"Invalid numeric value for {feature}")

        frame = pd.DataFrame(rows, columns=FEATURES)

        predictions = np.asarray(
            self.model.predict(frame),
            dtype=np.float64,
        ).reshape(-1)

        if not np.isfinite(predictions).all():
            raise RuntimeError("Model produced non-finite predictions.")

        return {
            "model_name": MODEL_NAME,
            "model_version": MODEL_VERSION,
            "target": TARGET,
            "predictions": [
                {"predicted_sales": float(value)}
                for value in predictions
            ],
        }
