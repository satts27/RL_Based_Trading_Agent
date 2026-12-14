from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from mlflow_tracking import (
    log_artifact,
    log_metrics,
    run_was_imported,
    set_experiment,
    start_run,
)


BASE_DIR = Path(__file__).resolve().parent
SUMMARY_FILES = {
    "baseline": BASE_DIR / "outputs" / "ensemble_summary.csv",
    "finbert": BASE_DIR / "outputs" / "bert_ensemble_summary.csv",
    "multimodal": BASE_DIR / "outputs" / "multimodal_ensemble_summary.csv",
}
MULTIMODAL_PROGRESS_FILE = (
    BASE_DIR / "outputs" / "multimodal_pretrain_progress.csv"
)
MULTIMODAL_CHECKPOINT = (
    BASE_DIR / "outputs" / "multimodal_transformer_latest.pt"
)
ALGORITHMS = {
    "A2C": ("a2c_sharpe", "a2c_final_value", "a2c_model_path"),
    "PPO": ("ppo_sharpe", "ppo_final_value", "ppo_model_path"),
    "DDPG": ("ddpg_sharpe", "ddpg_final_value", "ddpg_model_path"),
}


def import_existing_experiments() -> None:
    for experiment_name, summary_path in SUMMARY_FILES.items():
        if not summary_path.is_file():
            print(f"Skipping {experiment_name}: no summary at {summary_path}")
            continue

        experiment = set_experiment(experiment_name)
        summary = pd.read_csv(summary_path)

        for _, row in summary.iterrows():
            for algorithm, (sharpe_key, value_key, model_key) in ALGORITHMS.items():
                import_key = (
                    f"historical:{experiment_name}:"
                    f"{row['iteration']}:{algorithm}"
                )
                if run_was_imported(experiment.experiment_id, import_key):
                    continue

                model_path = Path(str(row[model_key]))
                if not model_path.is_absolute():
                    model_path = BASE_DIR / model_path

                with start_run(
                    run_name=(
                        f"historical-window-{row['window']}-{algorithm}"
                    ),
                    params={
                        "algorithm": algorithm,
                        "iteration": int(row["iteration"]),
                        "window": int(row["window"]),
                        "validation_start": row["validation_start"],
                        "validation_end": row["validation_end"],
                        "trade_end": row["trade_end"],
                        "test_start": row["test_start"],
                        "test_end": row["test_end"],
                        "best_model": row["best_model"],
                    },
                    tags={
                        "import_key": import_key,
                        "source": "existing_summary_csv",
                        "historical": "true",
                    },
                ):
                    log_metrics({
                        "validation_sharpe": float(row[sharpe_key]),
                        "validation_final_value": float(row[value_key]),
                    })
                    if model_path.is_file():
                        log_artifact(model_path, artifact_path="models")
                    else:
                        print(f"Warning: model artifact not found: {model_path}")

        summary_import_key = f"historical-summary:{experiment_name}"
        if not run_was_imported(experiment.experiment_id, summary_import_key):
            with start_run(
                run_name=f"historical-summary-{experiment_name}",
                tags={
                    "import_key": summary_import_key,
                    "source": "existing_summary_csv",
                    "historical": "true",
                },
            ):
                log_artifact(summary_path, artifact_path="summaries")
        print(f"Imported existing {experiment_name} results from {summary_path}")

    import_multimodal_pretraining()


def import_multimodal_pretraining() -> None:
    if not MULTIMODAL_PROGRESS_FILE.is_file() and not MULTIMODAL_CHECKPOINT.is_file():
        return

    experiment = set_experiment("multimodal")
    import_key = "historical:multimodal:pretraining"
    if run_was_imported(experiment.experiment_id, import_key):
        return

    progress = (
        pd.read_csv(MULTIMODAL_PROGRESS_FILE)
        if MULTIMODAL_PROGRESS_FILE.is_file()
        else pd.DataFrame()
    )
    with start_run(
        run_name="historical-transformer-pretraining",
        params={"epochs": len(progress)},
        tags={
            "import_key": import_key,
            "source": "existing_training_artifacts",
            "historical": "true",
        },
    ):
        if MULTIMODAL_PROGRESS_FILE.is_file():
            log_artifact(MULTIMODAL_PROGRESS_FILE, artifact_path="training")
            for _, row in progress.iterrows():
                log_metrics(
                    {"pretraining_average_loss": float(row["average_loss"])},
                    step=int(row["epoch"]),
                )
        if MULTIMODAL_CHECKPOINT.is_file():
            log_artifact(MULTIMODAL_CHECKPOINT, artifact_path="transformer")
    print("Imported existing multimodal transformer pretraining artifacts")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Import saved ensemble summaries and models into MLflow."
    )
    parser.parse_args()
    import_existing_experiments()


if __name__ == "__main__":
    main()
