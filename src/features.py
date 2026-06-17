"""Feature engineering pipeline for the Telco Customer Churn dataset."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from loguru import logger
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "telco_churn.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
PREPROCESSOR_PATH = PROCESSED_DIR / "preprocessor.joblib"
METADATA_PATH = PROCESSED_DIR / "feature_metadata.json"

NUMERIC_COLUMNS = ["tenure", "MonthlyCharges", "TotalCharges"]
TARGET_COLUMN = "Churn"
ID_COLUMN = "customerID"


def load_raw_data(path: str | Path = DATA_PATH) -> pd.DataFrame:
    """Load the raw Telco churn CSV file."""
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Raw data file not found: {csv_path}")
    logger.info("Loading raw data from {}", csv_path)
    return pd.read_csv(csv_path)


def _normalize_total_charges(df: pd.DataFrame) -> pd.DataFrame:
    """Convert TotalCharges to numeric and impute missing values with the median."""
    result = df.copy()
    result["TotalCharges"] = pd.to_numeric(result["TotalCharges"], errors="coerce")
    median = float(result["TotalCharges"].median())
    result["TotalCharges"] = result["TotalCharges"].fillna(median)
    return result


def _build_metadata(raw_df: pd.DataFrame, feature_df: pd.DataFrame, scaler: StandardScaler) -> dict[str, Any]:
    """Build serializable feature metadata for training and inference parity."""
    categorical_columns = [
        col
        for col in raw_df.columns
        if col not in {ID_COLUMN, TARGET_COLUMN, *NUMERIC_COLUMNS}
        and raw_df[col].dtype == "object"
    ]
    categories = {
        col: sorted(raw_df[col].dropna().astype(str).unique().tolist())
        for col in categorical_columns
    }
    defaults: dict[str, Any] = {}
    for col in raw_df.columns:
        if col in {ID_COLUMN, TARGET_COLUMN}:
            continue
        if col in NUMERIC_COLUMNS:
            defaults[col] = float(pd.to_numeric(raw_df[col], errors="coerce").median())
        else:
            mode = raw_df[col].mode(dropna=True)
            defaults[col] = str(mode.iloc[0]) if not mode.empty else ""

    return {
        "numeric_columns": NUMERIC_COLUMNS,
        "categorical_columns": categorical_columns,
        "categories": categories,
        "feature_columns": feature_df.columns.tolist(),
        "defaults": defaults,
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
    }


def fit_transform_features(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, StandardScaler, dict[str, Any]]:
    """Fit preprocessing on raw data and return model-ready features, target, scaler, and metadata."""
    df = raw_df.copy()
    if ID_COLUMN in df.columns:
        df = df.drop(columns=[ID_COLUMN])

    df = _normalize_total_charges(df)
    df[TARGET_COLUMN] = df[TARGET_COLUMN].map({"Yes": 1, "No": 0})
    if df[TARGET_COLUMN].isna().any():
        raise ValueError("Churn column contains values outside {'Yes', 'No'}")

    y = df[TARGET_COLUMN].astype(int)
    X_raw = df.drop(columns=[TARGET_COLUMN])
    categorical_columns = [col for col in X_raw.select_dtypes(include=["object"]).columns]

    scaler = StandardScaler()
    X_raw[NUMERIC_COLUMNS] = scaler.fit_transform(X_raw[NUMERIC_COLUMNS])
    X = pd.get_dummies(X_raw, columns=categorical_columns, drop_first=False, dtype=float)
    X = X.sort_index(axis=1)

    metadata = _build_metadata(raw_df, X, scaler)
    return X, y, scaler, metadata


def transform_raw_features(raw: dict[str, Any] | pd.DataFrame, metadata: dict[str, Any], scaler: StandardScaler) -> pd.DataFrame:
    """Transform raw customer features with saved training metadata for inference."""
    if isinstance(raw, dict):
        df = pd.DataFrame([raw])
    else:
        df = raw.copy()

    for col, default in metadata["defaults"].items():
        if col not in df.columns:
            df[col] = default

    df = df.drop(columns=[ID_COLUMN, TARGET_COLUMN], errors="ignore")
    df = _normalize_total_charges(df)

    for col in metadata["numeric_columns"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(metadata["defaults"][col])
    for col in metadata["categorical_columns"]:
        df[col] = df[col].fillna(metadata["defaults"].get(col, "")).astype(str)

    df[metadata["numeric_columns"]] = scaler.transform(df[metadata["numeric_columns"]])
    X = pd.get_dummies(df, columns=metadata["categorical_columns"], drop_first=False, dtype=float)
    X = X.reindex(columns=metadata["feature_columns"], fill_value=0.0)
    return X


def save_processed_data(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    scaler: StandardScaler,
    metadata: dict[str, Any],
    output_dir: str | Path = PROCESSED_DIR,
) -> None:
    """Persist processed splits and preprocessing artifacts."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    X_train.to_csv(out / "X_train.csv", index=False)
    X_test.to_csv(out / "X_test.csv", index=False)
    y_train.to_csv(out / "y_train.csv", index=False, header=True)
    y_test.to_csv(out / "y_test.csv", index=False, header=True)
    joblib.dump({"scaler": scaler, "metadata": metadata}, out / "preprocessor.joblib")
    (out / "feature_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    logger.info("Saved processed data and preprocessing artifacts to {}", out)


def build_features(
    data_path: str | Path = DATA_PATH,
    output_dir: str | Path = PROCESSED_DIR,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Load raw data, engineer features, split train/test, and persist artifacts."""
    raw_df = load_raw_data(data_path)
    X, y, scaler, metadata = fit_transform_features(raw_df)
    stratify = y if y.nunique() == 2 and y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )
    save_processed_data(X_train, X_test, y_train, y_test, scaler, metadata, output_dir)
    logger.info("Feature engineering complete: train={} test={}", X_train.shape, X_test.shape)
    return X_train, X_test, y_train, y_test


def load_processed_data(processed_dir: str | Path = PROCESSED_DIR) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Load processed train/test splits from disk, generating them if missing."""
    directory = Path(processed_dir)
    required = ["X_train.csv", "X_test.csv", "y_train.csv", "y_test.csv"]
    if not all((directory / name).exists() for name in required):
        logger.warning("Processed data missing; running feature engineering first")
        return build_features()

    X_train = pd.read_csv(directory / "X_train.csv")
    X_test = pd.read_csv(directory / "X_test.csv")
    y_train = pd.read_csv(directory / "y_train.csv").squeeze("columns")
    y_test = pd.read_csv(directory / "y_test.csv").squeeze("columns")
    return X_train, X_test, y_train, y_test


def load_preprocessor(path: str | Path = PREPROCESSOR_PATH) -> tuple[StandardScaler, dict[str, Any]]:
    """Load the saved scaler and feature metadata."""
    artifact_path = Path(path)
    if not artifact_path.exists():
        logger.warning("Preprocessor missing; running feature engineering first")
        build_features()
    bundle = joblib.load(artifact_path)
    return bundle["scaler"], bundle["metadata"]


if __name__ == "__main__":
    build_features()
