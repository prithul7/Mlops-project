# Run Log – ATM Cash Demand Pipeline (G178 / MP262)

---

## Stage 1 — Data Validation & Discovery

**Date:** `2026-11-20 23:14`
**Author:** `Uday Singh`
**Script:** `src/check_data_issues.py`, `src/baseline.py`

**Result:**
- Ran `src/check_data_issues.py` against `data/raw/train.csv` (1 000 rows, Jan–Jun 2026).
- Identified all seven categories of data quality issues and recorded findings in `reports/findings.yaml`.
- DVC initialized; `data/raw/train.csv` and `data/raw/later.csv` tracked via `.dvc` files and committed.
- README written with group id, problem id, and all enrolment numbers.

**Issues found:**
| Kind | Present | Detail |
|---|---|---|
| leaking_column | — | No column leaked (target not in holdout) |
| unit_mixup | Yes | `distance_to_market_km` in Market rows stored as metres; factor = 1000 |
| sentinel_value | — | Investigated; not found |
| duplicate_rows | — | Investigated; not found |
| stuck_sensor | — | Investigated; not found |
| target_typos | Yes | Small count of `withdrawal_thousand_rs` values ≥ 2 000 (extra zero) |
| spelling_variants | Yes | `atm_type` has mixed case / trailing spaces variants |

---

## Stage 2 — Initial v1 Model Training & MLflow Registration

**Date:** `2026-11-20 23:15`
**Author:** `Uday Singh`
**Script:** `src/atm_demand/train.py`

**Result:**
- Cleaned `train.csv` with `src/atm_demand/preprocess.py` (`clean_data(is_train=True)`).
- Trained three candidate regressors (Ridge, RandomForestRegressor, GradientBoostingRegressor).
- Logged all three runs to MLflow experiment `atm_cash_demand_g178` (SQLite backend `mlflow.db`).
- Each run records `data_sha256`, `train_mae`, and `val_mae` metrics.
- Best model (lowest validation MAE) registered as version 1 of `atm_cash_demand_model` with alias `@champion`.
- Champion pipeline serialized to `models/model.joblib`.
- `reports/findings.yaml` tracking section updated with run id and model name.

---

## Stage 3 — FastAPI Deployment, Docker, Kubernetes & CI

**Date:** `2026-11-20 23:17`
**Author:** `Uday Singh`
**Files:** `app/main.py`, `Dockerfile`, `.dockerignore`, `k8s/deployment.yaml`, `k8s/service.yaml`, `.github/workflows/ci.yml`

**Result:**
- FastAPI service implemented in `app/main.py`:
  - `POST /predict` with Pydantic schema enforcing client rules (avg_ticket_rs ≤ 8 500; distance_to_market_km ≥ 0; invalid inputs return HTTP 422).
  - `GET /health` returns `{"status": "ok"}`.
  - JSON-structured logging (one line per prediction, no PII).
- Dockerfile based on `python:3.12-slim`; requirements installed before code copy; `EXPOSE 8000`.
- Kubernetes Deployment `mp262-api` (4 replicas, image `mp262-api:1.0`, port 8 000) and Service `mp262-svc` (port 80 → 8 000) written to `k8s/`.
- GitHub Actions workflow (`.github/workflows/ci.yml`) triggers on `push`, installs `requirements.txt`, runs `pytest`; CI passed (green tick on Actions tab).

---

## Stage 4 — Monitoring, Retraining (v2) & Holdout Predictions

**Date:** `2026-11-29 23:30`
**Author:** `Uday Singh`
**Scripts:** `src/atm_demand/monitor_retrain.py`, `src/atm_demand/predict_holdout.py`

### Part 1 — PSI Drift, MAE-by-Group, v2 Retrain & Promotion

**Script:** `src/atm_demand/monitor_retrain.py`

- Computed Population Stability Index (PSI, 10 bins) for every numeric feature between cleaned `train.csv` and `later.csv`.
- `avg_ticket_rs` was the most-drifted column.
- Evaluated v1 MAE separately for each `area` value on the full `later.csv`.
- `Residential` was the worst-served group.
- Sorted `later.csv` by date; retrained v2 on `train.csv` + first 70% of `later.csv`.
- Compared v1 and v2 on the last 30% check set.
- v2 MAE on check set improved by **27.5%** relative to v1 — exceeds the 5% promotion threshold.
- **Decision: promote** — v2 registered as the new `@champion` in MLflow Model Registry.
- Updated `reports/findings.yaml` with all monitoring metrics and decision.

### Part 2 — Holdout Predictions

**Script:** `src/atm_demand/predict_holdout.py`

```
python -m src.atm_demand.predict_holdout
```

- Loaded champion model from `models/model.joblib`.
- Read `data/raw/holdout_features.csv` (250 records, September 2026).
- Preprocessed using `clean_data(df, is_train=False)`.
- Generated 250 predictions for `withdrawal_thousand_rs`.
- Saved to `predictions/holdout_predictions.csv` (columns: `record_id`, `prediction`; 250 rows + header = 251 lines).
- Row count verified: 250 data rows ✓.

---

## End-to-End Pipeline Summary

| Stage | Status | Key Output |
|---|---|---|
| 1 — Data Validation | ✅ Done | `reports/findings.yaml` (data issues), DVC-tracked raw data |
| 2 — v1 Training | ✅ Done | `mlflow.db` (3+ runs), `models/model.joblib`, `@champion` alias v1 |
| 3 — API + CI/CD | ✅ Done | Green CI, `app/main.py`, `Dockerfile`, `k8s/` files |
| 4 — Monitoring + Retrain | ✅ Done | v2 promoted, `predictions/holdout_predictions.csv` (250 rows) |
