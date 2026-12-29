"""Benchmark Locust de l'API de prédiction des ventes."""

import math
import os
import random

from locust import HttpUser, between, task

from payloads import load_rows, v1_body

ISVC_HOST = os.getenv("ISVC_HOST", "")
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "1"))

if BATCH_SIZE < 1 or BATCH_SIZE > 1000:
    raise ValueError("BATCH_SIZE doit être compris entre 1 et 1000.")

ROWS = load_rows()

if not ROWS:
    raise RuntimeError("Aucune observation disponible pour Locust.")


class SalesPredictUser(HttpUser):
    wait_time = between(0.1, 0.3)

    def on_start(self):
        if ISVC_HOST:
            self.client.headers["Host"] = ISVC_HOST

    @task
    def predict_sales(self):
        batch = random.choices(ROWS, k=BATCH_SIZE)

        with self.client.post(
            "/predict",
            json=v1_body(batch),
            name="/predict",
            catch_response=True,
            timeout=30,
        ) as response:
            if response.status_code != 200:
                response.failure(f"HTTP {response.status_code}")
                return

            try:
                result = response.json()
                predictions = result["predictions"]

                if result.get("target") != "Daily_Sales":
                    raise ValueError("Mauvaise cible")

                if len(predictions) != len(batch):
                    raise ValueError("Nombre de prédictions incorrect")

                for prediction in predictions:
                    value = prediction["predicted_sales"]
                    if not math.isfinite(float(value)):
                        raise ValueError("Prédiction non finie")

            except (ValueError, KeyError, TypeError) as exc:
                response.failure(f"Réponse invalide : {exc}")
