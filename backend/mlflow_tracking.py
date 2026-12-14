from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

import mlflow


TRACKING_DIR = Path(__file__).resolve().parent / "mlruns"
TRACKING_DATABASE = Path(__file__).resolve().parent / "mlflow.db"
DEFAULT_TRACKING_URI = f"sqlite:///{TRACKING_DATABASE.as_posix()}"
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI)
mlflow.set_tracking_uri(TRACKING_URI)


def set_experiment(experiment_name: str):
    experiment = mlflow.get_experiment_by_name(experiment_name)
    if experiment is not None:
        return mlflow.set_experiment(experiment_id=experiment.experiment_id)

    if TRACKING_URI == DEFAULT_TRACKING_URI:
        experiment_id = mlflow.create_experiment(
            experiment_name,
            artifact_location=(TRACKING_DIR / experiment_name).as_uri(),
        )
        return mlflow.set_experiment(experiment_id=experiment_id)
    return mlflow.set_experiment(experiment_name)


def start_run(
    experiment_name: str | None = None,
    run_name: str | None = None,
    params: dict[str, Any] | None = None,
    tags: dict[str, str] | None = None,
):
    if experiment_name is not None:
        set_experiment(experiment_name)

    run = mlflow.start_run(
        run_name=run_name,
        nested=mlflow.active_run() is not None,
        tags=tags,
    )
    if params:
        log_params(params)
    return run


def log_params(params: dict[str, Any]) -> None:
    mlflow.log_params({
        key: str(value) if value is not None else "None"
        for key, value in params.items()
    })


def log_metrics(
    metrics: dict[str, int | float],
    step: int | None = None,
) -> None:
    finite_metrics = {
        key: float(value)
        for key, value in metrics.items()
        if math.isfinite(float(value))
    }
    if finite_metrics:
        mlflow.log_metrics(finite_metrics, step=step)


def log_artifact(path: str | Path, artifact_path: str | None = None) -> None:
    artifact = Path(path)
    if not artifact.is_file():
        raise FileNotFoundError(f"MLflow artifact does not exist: {artifact}")
    mlflow.log_artifact(str(artifact), artifact_path=artifact_path)


def run_was_imported(experiment_id: str, import_key: str) -> bool:
    from mlflow.tracking import MlflowClient

    client = MlflowClient()
    return bool(client.search_runs(
        experiment_ids=[experiment_id],
        filter_string=f"tags.import_key = '{import_key}'",
        max_results=1,
    ))
