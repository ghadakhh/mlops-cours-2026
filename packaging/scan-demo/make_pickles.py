import os
import pickle
from pathlib import Path

HERE = Path(__file__).resolve().parent

class Payload:
    def __reduce__(self):
        return (
            os.system,
            ("echo '[pickle piege] detection de os.system'",)
        )

# Pickle de démonstration sans charge dangereuse
with open(HERE / "model.pkl", "wb") as f:
    pickle.dump(
        {"model_name": "sales-forecasting-model", "model_version": "5"},
        f
    )

# Pickle contenant un opérateur dangereux, jamais à charger
with open(HERE / "malicious.pkl", "wb") as f:
    pickle.dump(
        {"model": "sales-forecasting-model", "metadata": Payload()},
        f
    )

print("Deux fichiers de démonstration créés.")
