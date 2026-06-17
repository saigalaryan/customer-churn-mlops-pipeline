"""Inference utilities for churn prediction."""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from loguru import logger
from xgboost import XGBClassifier

try:
    import mlflow
    import mlflow.pyfunc
except Exception as exc:  # pragma: no cover - depends on optional local MLflow install
    mlflow = None
    logger.warning("MLflow unavailable; serving will use local/fallback model only: {}", exc)

try:
    import shap
except Exception as exc:  # pragma: no cover - depends on optional local SHAP install
    shap = None
    logger.warning("SHAP unavailable; explanations will use fallback feature magnitudes: {}", exc)

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.features import PROCESSED_DIR, load_preprocessor, transform_raw_features

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOCAL_MODEL_PATH = PROJECT_ROOT / "models" / "churn_xgboost.json"
METRICS_PATH = PROJECT_ROOT / "reports" / "metrics.json"
MODEL_NAME = "ChurnPredictor"


class ChurnPredictor:
    """Production inference wrapper with preprocessing and SHAP explanations."""

    def __init__(self, stage: str = "Production") -> None:
        """Load the production model and preprocessing artifacts."""
        self.stage = stage
        self.scaler, self.metadata = load_preprocessor(PROCESSED_DIR / "preprocessor.joblib")
        self.model: Any | None = None
        self.model_source = "fallback"
        self.model_version = "unavailable"
        self.last_trained = None
        self._load_model()

    def _load_model(self) -> None:
        """Load a model from MLflow registry, then local XGBoost artifact, then fallback scoring."""
        if mlflow is not None:
            tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
            if tracking_uri:
                mlflow.set_tracking_uri(tracking_uri)
            try:
                model_uri = f"models:/{MODEL_NAME}/{self.stage}"
                self.model = mlflow.pyfunc.load_model(model_uri)
                self.model_source = model_uri
                self.model_version = self.stage
                logger.info("Loaded model from {}", model_uri)
                return
            except Exception as exc:
                logger.warning("MLflow production model unavailable: {}", exc)

        if LOCAL_MODEL_PATH.exists():
            model = XGBClassifier()
            model.load_model(LOCAL_MODEL_PATH)
            self.model = model
            self.model_source = str(LOCAL_MODEL_PATH)
            self.model_version = "local"
            logger.info("Loaded local model from {}", LOCAL_MODEL_PATH)
            return

        logger.warning("No trained model found; using deterministic local fallback scorer")

    def _predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return churn probabilities from the loaded model or fallback scorer."""
        if self.model is None:
            tenure = X.get("tenure", pd.Series([0] * len(X))).to_numpy()
            monthly = X.get("MonthlyCharges", pd.Series([0] * len(X))).to_numpy()
            logits = 0.6 * monthly - 0.9 * tenure
            return 1 / (1 + np.exp(-logits))
        predictions = self.model.predict(X)
        arr = np.asarray(predictions)
        if arr.ndim == 2 and arr.shape[1] >= 2:
            return arr[:, 1]
        if hasattr(self.model, "predict_proba"):
            return self.model.predict_proba(X)[:, 1]
        return arr.astype(float)

    def _top_shap_features(self, X: pd.DataFrame) -> list[dict[str, float | str]]:
        """Return the top three absolute SHAP contributions for a single row."""
        if shap is None or self.model is None or not hasattr(self.model, "get_booster"):
            values = X.iloc[0].abs().sort_values(ascending=False).head(3)
            return [{"feature": str(k), "contribution": float(v)} for k, v in values.items()]
        try:
            explainer = shap.TreeExplainer(self.model)
            shap_values = explainer.shap_values(X)
            row = pd.Series(np.asarray(shap_values)[0], index=X.columns)
            return [
                {"feature": str(feature), "contribution": float(row[feature])}
                for feature in row.abs().sort_values(ascending=False).head(3).index
            ]
        except Exception as exc:
            logger.warning("SHAP explanation unavailable: {}", exc)
            return []

    def predict(self, raw_features: dict[str, Any] | pd.DataFrame) -> dict[str, Any]:
        """Predict churn from raw customer features."""
        X = transform_raw_features(raw_features, self.metadata, self.scaler)
        probability = float(self._predict_proba(X)[0])
        return {
            "prediction": int(probability >= 0.5),
            "probability": probability,
            "top_features": self._top_shap_features(X),
        }

    def health(self) -> dict[str, Any]:
        """Return model serving health metadata."""
        accuracy = None
        if METRICS_PATH.exists():
            accuracy = json.loads(METRICS_PATH.read_text(encoding="utf-8")).get("accuracy")
            self.last_trained = datetime.fromtimestamp(METRICS_PATH.stat().st_mtime, tz=timezone.utc).isoformat()
        return {
            "status": "ok" if self.model is not None else "degraded",
            "model_version": self.model_version,
            "last_trained": self.last_trained,
            "accuracy": accuracy,
            "model_source": self.model_source,
        }


def predict(raw_features: dict[str, Any] | pd.DataFrame) -> dict[str, Any]:
    """Convenience function for one-off predictions."""
    return ChurnPredictor().predict(raw_features)
