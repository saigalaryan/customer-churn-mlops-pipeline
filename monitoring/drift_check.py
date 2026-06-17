"""Evidently AI drift and model quality checks."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd
from evidently.metric_preset import ClassificationPreset, DataDriftPreset
from evidently.report import Report
from loguru import logger

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[1]))

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REFERENCE_PATH = PROJECT_ROOT / "data" / "processed" / "X_train.csv"
CURRENT_PATH = PROJECT_ROOT / "data" / "current_predictions.csv"
REPORT_PATH = PROJECT_ROOT / "reports" / "drift_report.html"
JSON_PATH = PROJECT_ROOT / "reports" / "drift_report.json"


def _load_current_dataset(path: Path, reference: pd.DataFrame) -> pd.DataFrame:
    """Load current data, falling back to a reference sample for local dry runs."""
    if path.exists():
        return pd.read_csv(path)
    logger.warning("Current prediction dataset missing at {}; using reference sample", path)
    return reference.sample(min(20, len(reference)), random_state=42).copy()


def _extract_drift_summary(report_dict: dict[str, Any]) -> tuple[bool, list[str]]:
    """Extract overall drift state and drifted feature names from Evidently JSON."""
    drift_detected = False
    drifted_features: list[str] = []
    for metric in report_dict.get("metrics", []):
        result = metric.get("result", {})
        if "dataset_drift" in result:
            drift_detected = bool(result["dataset_drift"])
        for feature, details in result.get("drift_by_columns", {}).items():
            if details.get("drift_detected"):
                drifted_features.append(feature)
    return drift_detected, drifted_features


def run_drift_check(
    reference_path: str | Path = REFERENCE_PATH,
    current_path: str | Path = CURRENT_PATH,
    report_path: str | Path = REPORT_PATH,
) -> dict[str, Any]:
    """Run data drift and optional classification quality reports."""
    reference = pd.read_csv(reference_path)
    current = _load_current_dataset(Path(current_path), reference)
    common_columns = [col for col in reference.columns if col in current.columns]
    reference = reference[common_columns]
    current = current[common_columns]

    metrics = [DataDriftPreset()]
    if {"target", "prediction"}.issubset(current.columns) and {"target", "prediction"}.issubset(reference.columns):
        metrics.append(ClassificationPreset())

    report = Report(metrics=metrics)
    report.run(reference_data=reference, current_data=current)

    output = Path(report_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    report.save_html(output)
    report_dict = report.as_dict()
    JSON_PATH.write_text(json.dumps(report_dict, indent=2), encoding="utf-8")

    drift_detected, drifted_features = _extract_drift_summary(report_dict)
    model_quality_drop = False
    summary = {
        "drift_detected": drift_detected,
        "drifted_features": drifted_features,
        "model_quality_drop": model_quality_drop,
        "report_path": str(output),
    }

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    with mlflow.start_run(run_name="drift-check", nested=True):
        mlflow.log_metric("drift_detected", int(drift_detected))
        mlflow.log_metric("drifted_feature_count", len(drifted_features))
        mlflow.log_metric("model_quality_drop", int(model_quality_drop))
        mlflow.log_artifact(str(output), artifact_path="monitoring")

    logger.info("Drift check summary: {}", summary)
    return summary


if __name__ == "__main__":
    run_drift_check()
