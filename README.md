# MLOps Churn Prediction Pipeline

Production-grade churn prediction pipeline for the Telco Customer Churn dataset using XGBoost, MLflow, Great Expectations, FastAPI, Evidently AI, Grafana, Docker, GitHub Actions, SageMaker, ECR, S3, CloudWatch, and Terraform.

## Architecture

```text
                 +-----------------------+
                 | data/telco_churn.csv  |
                 +-----------+-----------+
                             |
                             v
                +------------+-------------+
                | Great Expectations        |
                | src/validate.py           |
                +------------+-------------+
                             |
                             v
                +------------+-------------+
                | Feature Engineering       |
                | src/features.py           |
                | scaler + metadata         |
                +------------+-------------+
                             |
                             v
        +--------------------+--------------------+
        | XGBoost Training + Evaluation           |
        | src/train.py + src/evaluate.py          |
        | metrics, SHAP, ROC, confusion matrix    |
        +--------------------+--------------------+
                             |
                             v
          +------------------+------------------+
          | MLflow Tracking + Model Registry    |
          | model name: ChurnPredictor          |
          +------------------+------------------+
                             |
          +------------------+------------------+
          |                                     |
          v                                     v
 +--------+---------+                 +---------+--------+
 | FastAPI Serving  |                 | Drift Monitoring |
 | api/main.py      |                 | Evidently + jobs |
 +--------+---------+                 +---------+--------+
          |                                     |
          v                                     v
 +--------+---------+                 +---------+--------+
 | Docker + ECR     |                 | Grafana/Prometheus|
 | SageMaker        |                 | Slack/CloudWatch  |
 +------------------+                 +------------------+
```

## Quick Start

```bash
cd mlops-churn-pipeline
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python src/validate.py
python src/features.py
python src/train.py
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

API docs are available at `http://localhost:8000/docs`.

## Local Stack

```bash
docker compose up --build
```

Services:

- FastAPI: `http://localhost:8000`
- MLflow: `http://localhost:5000`
- Grafana: `http://localhost:3000` with `admin/admin`
- Prometheus: `http://localhost:9090`

## Make Commands

```bash
make validate
make train
make deploy
make monitor
make test
```

## Environment

Copy `.env.example` to `.env` for local development or configure the same values as GitHub Actions secrets.

```text
AWS_DEFAULT_REGION=ap-south-1
S3_DATA_BUCKET=mlops-churn-data
S3_ARTIFACTS_BUCKET=mlops-churn-artifacts
MLFLOW_TRACKING_URI=http://localhost:5000
SAGEMAKER_ENDPOINT_NAME=churn-predictor-prod
ECR_REPOSITORY=mlops-churn-api
```

## CI/CD Flow

Training workflow `.github/workflows/train.yml` runs on pushes to `main` that touch `data/` or `src/`, manual dispatch, pull requests, and `repository_dispatch` events from drift monitoring. It validates raw data, builds features, trains the model, logs artifacts to MLflow, uploads reports to S3, and comments metrics on PRs.

Deployment workflow `.github/workflows/deploy.yml` is production-environment gated. After manual approval, it builds the Docker image, pushes it to ECR, updates or creates the SageMaker endpoint, runs a smoke test, rolls back when configured, and posts deployment status to Slack.

## Terraform

```bash
cd terraform
terraform init
terraform plan
terraform apply
```

Terraform provisions:

- Versioned S3 bucket for raw data
- Versioned S3 bucket for MLflow artifacts
- ECR repository for the API image
- SageMaker model, endpoint configuration, and endpoint
- IAM role with S3, ECR, and CloudWatch permissions
- CloudWatch log group for monitoring alerts

## Prediction Example

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"gender":"Female","SeniorCitizen":0,"Partner":"Yes","Dependents":"No","tenure":12,"PhoneService":"Yes","MultipleLines":"No","InternetService":"DSL","OnlineSecurity":"No","OnlineBackup":"Yes","DeviceProtection":"No","TechSupport":"No","StreamingTV":"No","StreamingMovies":"No","Contract":"Month-to-month","PaperlessBilling":"Yes","PaymentMethod":"Electronic check","MonthlyCharges":65.2,"TotalCharges":782.4}'
```

## Data

The repository includes a compact Telco-compatible sample at `data/telco_churn.csv` so the pipeline runs immediately. Replace it with the full Telco Customer Churn CSV using the same column names for real training.
