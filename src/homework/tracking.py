import os

import mlflow

MANUAL_EXPERIMENT = "wine"
AUTOLOG_EXPERIMENT = "wine-autolog"


def configure_tracking(experiment: str | None = None) -> None:
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    if experiment is not None:
        mlflow.set_experiment(experiment)
