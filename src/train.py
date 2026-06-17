"""Train an XGBoost churn classifier with MLflow tracking and registration."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import mlflow
import mlflow.xgboost
import pandas as pd
from loguru import logger
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from xgboost import XGBClassifier

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.evaluate import evaluate_model
from src.features import load_processed_data

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
METRICS_PATH = PROJECT_ROOT / "reports" / "metrics.json"
MODEL_NAME = "ChurnPredictor"
EXPERIMENT_NAME = "churn-prediction"

DEFAULT_PARAMS: dict[str, Any] = {
    "n_estimators": 200,
    "max_depth": 6,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "eval_metric": "logloss",
    "random_state": 42,
}


def build_model(params: dict[str, Any] | None = None) -> XGBClassifier:
    """Create an XGBoost classifier with project defaults."""
    model_params = DEFAULT_PARAMS | (params or {})
    return XGBClassifier(**model_params)


def _get_current_production_auc(client: MlflowClient, model_name: str) -> float:
    """Fetch the current production ROC-AUC from MLflow, returning -1 when unavailable."""
    try:
        versions = client.get_latest_versions(model_name, stages=["Production"])
        if not versions:
            return -1.0
        run = client.get_run(versions[0].run_id)
        return float(run.data.metrics.get("roc_auc", -1.0))
    except Exception as exc:
        logger.warning("Could not read current production model: {}", exc)
        return -1.0


def _register_and_promote(run_id: str, metrics: dict[str, float], model_name: str = MODEL_NAME) -> None:
    """Register the run model and promote it to Production when it beats current Production ROC-AUC."""
    client = MlflowClient()
    current_auc = _get_current_production_auc(client, model_name)
    try:
        result = mlflow.register_model(f"runs:/{run_id}/model", model_name)
        logger.info("Registered {} version {}", model_name, result.version)
        if metrics["roc_auc"] > current_auc:
            client.transition_model_version_stage(
                name=model_name,
                version=result.version,
                stage="Production",
                archive_existing_versions=True,
            )
            logger.success(
                "Promoted {} version {} to Production: roc_auc {:.4f} > {:.4f}",
                model_name,
                result.version,
                metrics["roc_auc"],
                current_auc,
            )
        else:
            logger.info("Model not promoted: roc_auc {:.4f} <= production {:.4f}", metrics["roc_auc"], current_auc)
    except Exception as exc:
        logger.warning("Model registry operation skipped: {}", exc)


def train(params: dict[str, Any] | None = None) -> tuple[XGBClassifier, dict[str, float]]:
    """Train, evaluate, log, register, and locally persist the churn model."""
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "file://" + str(PROJECT_ROOT / "mlruns"))
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)

    X_train, X_test, y_train, y_test = load_processed_data()
    model = build_model(params)

    with mlflow.start_run() as run:
        logger.info("Training XGBoost model in MLflow run {}", run.info.run_id)
        model.fit(X_train, y_train)
        metrics, artifacts = evaluate_model(model, X_test, y_test)

        mlflow.log_params(model.get_params())
        mlflow.log_metrics(metrics)
        for artifact in artifacts.values():
            mlflow.log_artifact(str(artifact), artifact_path="figures")

        signature = infer_signature(X_test, model.predict_proba(X_test))
        mlflow.xgboost.log_model(
            xgb_model=model,
            artifact_path="model",
            signature=signature,
            input_example=X_test.head(3),
        )

        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        model.save_model(MODELS_DIR / "churn_xgboost.json")
        METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
        METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

        _register_and_promote(run.info.run_id, metrics)

    logger.success(
        "Training complete: accuracy={accuracy:.4f} precision={precision:.4f} recall={recall:.4f} f1={f1:.4f} roc_auc={roc_auc:.4f}",
        **metrics,
    )
    return model, metrics


if __name__ == "__main__":
    train()
