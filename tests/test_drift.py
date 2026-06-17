"""Tests for drift detection helpers."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.features import build_features
from monitoring.drift_check import run_drift_check


def test_drift_check_returns_expected_keys(tmp_path) -> None:
    """Drift check returns the documented summary keys."""
    build_features()
    report_path = tmp_path / "drift.html"
    summary = run_drift_check(report_path=report_path)
    assert {"drift_detected", "drifted_features", "model_quality_drop", "report_path"}.issubset(summary)
    assert report_path.exists()
