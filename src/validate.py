"""Great Expectations validation for raw Telco churn data."""

from __future__ import annotations

import json
from pathlib import Path

import great_expectations as ge
import pandas as pd
from loguru import logger

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "telco_churn.csv"
RESULTS_PATH = PROJECT_ROOT / "data" / "validation_results.json"

EXPECTED_COLUMNS = [
    "customerID",
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
    "Churn",
]


def validate_data(data_path: str | Path = DATA_PATH, results_path: str | Path = RESULTS_PATH) -> dict:
    """Validate the raw churn dataset and save Great Expectations results."""
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    logger.info("Validating data at {}", path)
    df = pd.read_csv(path)
    ge_df = ge.from_pandas(df)

    for column in EXPECTED_COLUMNS:
        ge_df.expect_column_to_exist(column)
    for column in ["tenure", "MonthlyCharges", "Churn"]:
        ge_df.expect_column_values_to_not_be_null(column)

    ge_df.expect_column_values_to_be_between("tenure", min_value=0, max_value=72)
    ge_df.expect_column_values_to_be_between("MonthlyCharges", min_value=18, max_value=120)
    ge_df.expect_column_values_to_be_in_set("Churn", ["Yes", "No"])

    result = ge_df.validate(result_format="SUMMARY")
    serializable = result.to_json_dict() if hasattr(result, "to_json_dict") else result

    output = Path(results_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(serializable, indent=2), encoding="utf-8")

    success = bool(serializable.get("success", False))
    evaluated = serializable.get("statistics", {}).get("evaluated_expectations", 0)
    successful = serializable.get("statistics", {}).get("successful_expectations", 0)
    if success:
        logger.success("Data validation passed: {}/{} expectations succeeded", successful, evaluated)
    else:
        logger.error("Data validation failed: {}/{} expectations succeeded", successful, evaluated)
        raise ValueError(f"Data validation failed. See {output}")
    return serializable


if __name__ == "__main__":
    validate_data()
