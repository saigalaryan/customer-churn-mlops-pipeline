"""Evaluation and explainability helpers for churn models."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from loguru import logger
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"


def compute_metrics(y_true: pd.Series | np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray) -> dict[str, float]:
    """Compute classification metrics for churn prediction."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)) if len(np.unique(y_true)) > 1 else 0.0,
    }


def save_confusion_matrix(y_true: pd.Series | np.ndarray, y_pred: np.ndarray, output_dir: str | Path = FIGURES_DIR) -> Path:
    """Generate and save a confusion matrix heatmap."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "confusion_matrix.png"
    matrix = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(6, 5))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", xticklabels=["No", "Yes"], yticklabels=["No", "Yes"])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Churn Confusion Matrix")
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()
    logger.info("Saved confusion matrix to {}", path)
    return path


def save_roc_curve(y_true: pd.Series | np.ndarray, y_proba: np.ndarray, output_dir: str | Path = FIGURES_DIR) -> Path:
    """Generate and save an ROC curve plot."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "roc_curve.png"

    plt.figure(figsize=(6, 5))
    if len(np.unique(y_true)) > 1:
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        auc = roc_auc_score(y_true, y_proba)
        plt.plot(fpr, tpr, label=f"ROC-AUC = {auc:.3f}")
    else:
        plt.plot([0, 1], [0, 1], label="ROC unavailable")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()
    logger.info("Saved ROC curve to {}", path)
    return path


def save_shap_summary(model: Any, X: pd.DataFrame, output_dir: str | Path = FIGURES_DIR, max_display: int = 15) -> Path:
    """Generate and save a SHAP summary plot for the top features."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "shap_summary.png"

    sample = X.sample(min(len(X), 500), random_state=42) if len(X) else X
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(sample)
    plt.figure()
    shap.summary_plot(shap_values, sample, max_display=max_display, show=False)
    plt.tight_layout()
    plt.savefig(path, dpi=160, bbox_inches="tight")
    plt.close()
    logger.info("Saved SHAP summary plot to {}", path)
    return path


def evaluate_model(model: Any, X_test: pd.DataFrame, y_test: pd.Series, output_dir: str | Path = FIGURES_DIR) -> tuple[dict[str, float], dict[str, Path]]:
    """Evaluate a fitted model and write standard artifacts."""
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    metrics = compute_metrics(y_test, y_pred, y_proba)
    artifacts = {
        "confusion_matrix": save_confusion_matrix(y_test, y_pred, output_dir),
        "roc_curve": save_roc_curve(y_test, y_proba, output_dir),
        "shap_summary": save_shap_summary(model, X_test, output_dir),
    }
    return metrics, artifacts
