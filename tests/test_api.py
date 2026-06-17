"""API endpoint tests."""

from __future__ import annotations

import sys
from pathlib import Path

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from api.main import app


VALID_PAYLOAD = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 12,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "DSL",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 65.2,
    "TotalCharges": 782.4,
}


def test_health_returns_200() -> None:
    """Health endpoint returns OK."""
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200


def test_predict_valid_input_probability_range() -> None:
    """Prediction endpoint returns a probability between zero and one."""
    with TestClient(app) as client:
        response = client.post("/predict", json=VALID_PAYLOAD)
    assert response.status_code == 200
    assert 0 <= response.json()["probability"] <= 1


def test_predict_missing_fields_returns_422() -> None:
    """Missing required customer fields should fail validation."""
    payload = VALID_PAYLOAD.copy()
    payload.pop("gender")
    with TestClient(app) as client:
        response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_invalid_types_returns_422() -> None:
    """Invalid field types should fail validation."""
    payload = VALID_PAYLOAD | {"tenure": "not-a-number"}
    with TestClient(app) as client:
        response = client.post("/predict", json=payload)
    assert response.status_code == 422
