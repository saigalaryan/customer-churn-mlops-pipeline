"""FastAPI application for serving churn predictions."""

from __future__ import annotations

import json
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger
from prometheus_fastapi_instrumentator import Instrumentator

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from api.schemas import ChurnPrediction, CustomerFeatures, HealthResponse
from src.predict import ChurnPredictor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
METRICS_PATH = PROJECT_ROOT / "reports" / "metrics.json"


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load the predictor once during application startup."""
    logger.info("Starting churn prediction API")
    app.state.predictor = ChurnPredictor()
    yield
    logger.info("Stopping churn prediction API")


app = FastAPI(title="MLOps Churn Prediction API", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
Instrumentator().instrument(app).expose(app, endpoint="/prometheus")


@app.middleware("http")
async def request_logging_middleware(request: Request, call_next):
    """Log request method, path, status code, and latency."""
    start = time.perf_counter()
    response = await call_next(request)
    latency_ms = (time.perf_counter() - start) * 1000
    logger.info("{} {} -> {} ({:.2f} ms)", request.method, request.url.path, response.status_code, latency_ms)
    return response


@app.post("/predict", response_model=ChurnPrediction)
async def predict_churn(features: CustomerFeatures, request: Request) -> ChurnPrediction:
    """Predict whether a customer is likely to churn."""
    try:
        predictor: ChurnPredictor = request.app.state.predictor
        result = predictor.predict(features.model_dump())
        return ChurnPrediction(
            churn=bool(result["prediction"]),
            probability=result["probability"],
            top_features=result["top_features"],
        )
    except Exception as exc:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc


@app.post("/invocations", response_model=ChurnPrediction)
async def sagemaker_invocations(features: CustomerFeatures, request: Request) -> ChurnPrediction:
    """SageMaker-compatible prediction route."""
    return await predict_churn(features, request)


@app.get("/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse:
    """Return API and model health details."""
    predictor: ChurnPredictor = request.app.state.predictor
    payload = predictor.health()
    return HealthResponse(**{key: payload.get(key) for key in HealthResponse.model_fields})


@app.get("/ping")
async def sagemaker_ping(request: Request) -> dict[str, str]:
    """SageMaker-compatible health route."""
    predictor: ChurnPredictor = request.app.state.predictor
    return {"status": predictor.health()["status"]}


@app.get("/metrics")
async def model_metrics() -> dict:
    """Return the latest persisted model performance metrics."""
    if not METRICS_PATH.exists():
        return {"status": "metrics_unavailable"}
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=False)
