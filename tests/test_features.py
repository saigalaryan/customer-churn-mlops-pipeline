"""Tests for feature engineering."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.features import build_features, load_preprocessor


def test_feature_engineering_output_shape() -> None:
    """Feature engineering returns aligned train and test matrices."""
    X_train, X_test, y_train, y_test = build_features()
    assert X_train.shape[1] == X_test.shape[1]
    assert len(X_train) == len(y_train)
    assert len(X_test) == len(y_test)


def test_no_nulls_in_output() -> None:
    """Processed features should not contain null values."""
    X_train, X_test, _, _ = build_features()
    assert not X_train.isnull().any().any()
    assert not X_test.isnull().any().any()


def test_correct_columns_present() -> None:
    """Expected engineered numeric columns are present and ID/target are absent from features."""
    X_train, _, _, _ = build_features()
    assert "tenure" in X_train.columns
    assert "MonthlyCharges" in X_train.columns
    assert "TotalCharges" in X_train.columns
    assert "customerID" not in X_train.columns
    assert "Churn" not in X_train.columns


def test_train_test_split_ratio() -> None:
    """Train/test split should be approximately 80/20."""
    X_train, X_test, _, _ = build_features()
    ratio = len(X_test) / (len(X_train) + len(X_test))
    assert np.isclose(ratio, 0.2, atol=0.05)


def test_scaler_is_fitted_properly() -> None:
    """Saved scaler includes fitted mean and scale parameters."""
    build_features()
    scaler, metadata = load_preprocessor()
    assert hasattr(scaler, "mean_")
    assert len(scaler.mean_) == 3
    assert metadata["numeric_columns"] == ["tenure", "MonthlyCharges", "TotalCharges"]
