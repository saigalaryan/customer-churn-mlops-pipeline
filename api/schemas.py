"""Pydantic request and response schemas for the churn API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

YesNo = Literal["Yes", "No"]


class CustomerFeatures(BaseModel):
    """Raw Telco customer attributes accepted by the prediction endpoint."""

    customerID: str | None = Field(default=None)
    gender: Literal["Female", "Male"] = Field(...)
    SeniorCitizen: int = Field(..., ge=0, le=1)
    Partner: YesNo = Field(...)
    Dependents: YesNo = Field(...)
    tenure: int = Field(..., ge=0, le=72)
    PhoneService: YesNo = Field(...)
    MultipleLines: Literal["No", "Yes", "No phone service"] = Field(...)
    InternetService: Literal["DSL", "Fiber optic", "No"] = Field(...)
    OnlineSecurity: Literal["No", "Yes", "No internet service"] = Field(...)
    OnlineBackup: Literal["No", "Yes", "No internet service"] = Field(...)
    DeviceProtection: Literal["No", "Yes", "No internet service"] = Field(...)
    TechSupport: Literal["No", "Yes", "No internet service"] = Field(...)
    StreamingTV: Literal["No", "Yes", "No internet service"] = Field(...)
    StreamingMovies: Literal["No", "Yes", "No internet service"] = Field(...)
    Contract: Literal["Month-to-month", "One year", "Two year"] = Field(...)
    PaperlessBilling: YesNo = Field(...)
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ] = Field(...)
    MonthlyCharges: float = Field(..., ge=18, le=120)
    TotalCharges: float | str | None = Field(default=None)


class FeatureContribution(BaseModel):
    """A single feature contribution for model explainability."""

    feature: str
    contribution: float


class ChurnPrediction(BaseModel):
    """Prediction response returned by the churn API."""

    churn: bool
    probability: float = Field(..., ge=0, le=1)
    top_features: list[FeatureContribution]


class HealthResponse(BaseModel):
    """Health response with serving and model metadata."""

    status: str
    model_version: str
    last_trained: str | None = None
    accuracy: float | None = None
