# MLOps Mini Project --- Group G178

## 1. Project Overview
- **Course**: SCSE3040 MLOps
- **Group ID**: G178
- **Problem ID**: MP262 --- ATM Cash Demand (Surat)
- **Client**: Surat Cooperative Bank
- **Target Variable**: `withdrawal_thousand_rs` (Continuous, Regression)
- **Primary Metric**: Mean Absolute Error (MAE)
- **Faculty Mentor**: Dr. Richa Sharma (Batch 47)

---

## 2. Team Members
| Enrolment No. | Name | GitHub Username | Role / Contribution |
|---|---|---|---|
| S24CSEU1852 | Prithul Jaiswal | `prithul7` | Service Lead: FastAPI app, Docker, K8s, CI workflow, Data diagnostics |
| S24CSEU1832 | Harshit Ranjan | `HarshitRanjan-gif` | Data & Model Lead: DVC, preprocessing pipeline, MLflow tracking & registry |
| S24CSEU1855 | Yashvardhan Singh | `yashvardhan1199` | Monitoring Lead: Pipeline diagram, PSI drift calculations, retraining |
| S24CSEU0097 | Uday Singh Pratap | `udaypratapsingh5767` | Ops & Documentation: Run-logs, holdout batch inference, validation |

---

## 3. End-to-End Pipeline Architecture
The complete MLOps workflow follows industry standard lifecycle stages:

![MLOps Pipeline Architecture](assets/pipeline.png)

```
[Raw Data / DVC] ➔ [Data Cleaning & Validation] ➔ [MLflow Experiment Tracking] ➔ [Champion Model Registry]
                                                                                          │
[Holdout Predictions] ◄── [Drift & Retraining (PSI)] ◄── [FastAPI + Docker + K8s] ◄──────┘
```

---

## 4. Repository Layout
```
Mlops-project/
├── .github/
│   └── workflows/
│       └── ci.yml                     # Automated GitHub Actions test suite (Green Tick)
├── app/
│   ├── __init__.py
│   └── main.py                        # FastAPI prediction service with Pydantic validation & JSON logging
├── assets/
│   └── pipeline.png                   # High-level pipeline diagram
├── data/
│   └── raw/
│       ├── train.csv.dvc              # DVC metadata for training dataset
│       ├── later.csv.dvc              # DVC metadata for live production monitoring data
│       └── holdout_features.csv       # Unlabelled holdout features for final evaluation
├── docs/
│   ├── GROUP.md                       # Group membership details
│   ├── PROBLEM.md                     # Client specifications and constraints
│   ├── STUDENT_HANDBOOK.md            # Course rubric & requirements
│   └── run_log.md                     # Comprehensive run & experiment log
├── k8s/
│   ├── deployment.yaml                # Kubernetes deployment (4 replicas, health probes)
│   └── service.yaml                   # Kubernetes ClusterIP service (port 80 -> 8000)
├── models/
│   └── model.joblib                   # Serialized champion model artifact
├── predictions/
│   └── holdout_predictions.csv        # Final holdout predictions (250 rows)
├── reports/
│   └── findings.yaml                  # Completed audit report (data issues, tracking, drift)
├── src/
│   ├── check_data_issues.py           # Stage 1: Diagnostic script for 7 data problems
│   └── atm_demand/
│       ├── __init__.py
│       ├── preprocess.py              # Modular data cleaning and feature encoding
│       ├── train.py                   # Stage 2: MLflow tracking and champion model training
│       ├── monitor_retrain.py         # Stage 4: PSI drift analysis and v2 retraining
│       └── predict_holdout.py         # Stage 4: Holdout dataset inference
├── tests/
│   ├── test_pipeline.py               # Unit tests for preprocessing & model inference
│   └── test_api.py                    # TestClient tests for FastAPI validation & health
├── .dockerignore
├── .dvcignore
├── .gitignore
├── Dockerfile                         # Container definition (python:3.12-slim)
├── mlflow.db                          # SQLite MLflow database containing experiment runs
├── params.yaml                        # Configuration parameters
├── pytest.ini
├── requirements.txt                   # Pinned dependency requirements
└── README.md
```

---

## 5. Stages Summary & Key Results

### Stage 1: Data Versioning & Data Quality Diagnostics
- Initialized DVC tracking for `train.csv` and `later.csv`.
- Discovered 4 hidden data issues using `src/check_data_issues.py`:
  - **Unit mixup**: `distance_to_market_km` in Market recorded in meters ($factor = 1000$).
  - **Stuck sensor**: `nearby_shops` constant at 49 between 2026-05-09 and 2026-05-31 (123 rows).
  - **Target typos**: 15 records with `withdrawal_thousand_rs` typed 10x too large ($\ge 2537.0$).
  - **Spelling variants**: `atm_type` had 19 noisy variations normalized into 3 valid categories (`bank_branch`, `mall`, `standalone`).

### Stage 2: Data Cleaning & MLflow Experiment Tracking
- Implemented robust cleaning pipeline in `src/atm_demand/preprocess.py`.
- Configured local MLflow tracking via SQLite (`sqlite:///mlflow.db`).
- Logged mandatory `data_sha256` parameter for reproducibility.
- Trained multiple model architectures (Ridge Regression, Random Forest, Gradient Boosting).
- Ridge pipeline achieved lowest validation MAE of `32.35` and was registered under alias **`champion`** (Version 1).

### Stage 3: API Service, Containerization, Kubernetes & CI/CD
- Built FastAPI service (`app/main.py`) with Pydantic domain rules:
  - `avg_ticket_rs <= 8500` (rejects values > 8500 with HTTP 422).
  - `distance_to_market_km >= 0.0` (rejects negative distances with HTTP 422).
- Added structured stdout JSON logging without recording personal data.
- Containerized via `Dockerfile` (`mp262-api:1.0`).
- Configured Kubernetes `k8s/deployment.yaml` with 4 replicas and `/health` readiness and liveness probes.
- GitHub Actions workflow (`.github/workflows/ci.yml`) runs on push and executes automated pytest suites (CI status: **Green**).

### Stage 4: Drift Monitoring, Retraining & Holdout Predictions
- Calculated 10-bin Population Stability Index (PSI) between cleaned `train.csv` and `later.csv`:
  - `avg_ticket_rs` exhibited significant drift ($PSI = 10.26$).
- Identified worst served area on incoming production data: **Residential** ($MAE = 257.39$).
- Retrained model v2 on `train.csv` + first 70% of `later.csv`:
  - v1 MAE on check set: `100.22`
  - v2 MAE on check set: `72.19`
  - Improvement: **27.97%** ($\ge 5\%$) $\implies$ **Decision: `promote`** (promoted v2 to `@champion`).
- Inferred predictions on `data/raw/holdout_features.csv` and generated `predictions/holdout_predictions.csv` (250 predictions).

---

## 6. How to Run Locally

### 1. Environment Setup
```bash
python -m venv .venv
source .venv/bin/activate       # On Linux/macOS
# or .\.venv\Scripts\Activate.ps1 # On Windows
pip install -r requirements.txt
```

### 2. Run Diagnostics & Training
```bash
# Data issues diagnostic
python src/check_data_issues.py

# MLflow model training & registration
python -m src.atm_demand.train

# Drift monitoring & model v2 retraining
python -m src.atm_demand.monitor_retrain

# Generate holdout predictions
python -m src.atm_demand.predict_holdout
```

### 3. Run Automated Tests
```bash
pytest -v
```

### 4. Run the Prediction API
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
# Health check: curl http://localhost:8000/health
```

### 5. Docker Build & Run
```bash
docker build -t mp262-api:1.0 .
docker run -p 8000:8000 mp262-api:1.0
```
