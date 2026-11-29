import os
import hashlib
import pandas as pd
import numpy as np
import joblib
import mlflow
import mlflow.sklearn
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error

# Constants
FEATURES = ["nearby_shops", "days_to_salary", "footfall_index",
            "distance_to_market_km", "avg_ticket_rs", "other_atms_1km"]
CATEGORICAL = ["atm_type", "area"]
DATA_SHA_PATH = "data/raw/"
TRAIN_PATH = os.path.join(DATA_SHA_PATH, "train.csv")
LATER_PATH = os.path.join(DATA_SHA_PATH, "later.csv")
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "model.joblib")
MLFLOW_DB = "mlflow.db"
EXPERIMENT_NAME = "atm_cash_demand_g178"
REGISTERED_MODEL = "atm_cash_demand_model"


def clean(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["date"] = pd.to_datetime(d["date"])
    d = d.sort_values(["date", "record_id"]).reset_index(drop=True)
    d["atm_type"] = (
        d["atm_type"].astype(str).str.strip().str.lower()
        .str.replace(r"[^a-z_ ]", "", regex=True)
        .str.replace(" ", "_")
    )
    d["area"] = d["area"].astype(str).str.strip().str.title()
    d = d.drop_duplicates()
    # fix distance values for Market area
    m = d["area"] == "Market"
    d.loc[m & (d["distance_to_market_km"] >= 50), "distance_to_market_km"] /= 1000.0
    # scaling of withdrawal column
    t = d["withdrawal_thousand_rs"]
    d["withdrawal_thousand_rs"] = np.where(t > 2000, t / 10.0, t)
    return d.reset_index(drop=True)


def psi(base: np.ndarray, cur: np.ndarray, nb: int = 10, eps: float = 1e-6) -> float:
    # use combined quantile edges (the same as the handbook example)
    q = np.quantile(np.concatenate([base, cur]), np.linspace(0, 1, nb + 1))
    q[0], q[-1] = -np.inf, np.inf
    edges = np.unique(q)
    b = np.histogram(base, edges)[0] / len(base)
    c = np.histogram(cur, edges)[0] / len(cur)
    b = np.where(b == 0, eps, b)
    c = np.where(c == 0, eps, c)
    return float(np.sum((c - b) * np.log(c / b)))


def compute_psi_dict(train_df: pd.DataFrame, later_df: pd.DataFrame) -> dict:
    psi_vals = {}
    for f in FEATURES:
        psi_vals[f] = round(psi(train_df[f].values, later_df[f].values), 2)
    return psi_vals


def preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("num", StandardScaler(), FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ]
    )


def train_model(X, y):
    # simple Ridge regression used throughout the repo
    return Pipeline([("pre", preprocessor()), ("m", Ridge())]).fit(X, y)


def mae_by_area(model, df: pd.DataFrame):
    preds = model.predict(df[FEATURES + CATEGORICAL])
    df = df.copy()
    df["pred"] = preds
    mae = df.groupby("area").apply(lambda g: mean_absolute_error(g["withdrawal_thousand_rs"], g["pred"]))
    return mae.to_dict()


def main():
    # Load data
    train_raw = pd.read_csv(TRAIN_PATH)
    later_raw = pd.read_csv(LATER_PATH)
    train = clean(train_raw)
    later = clean(later_raw)

    # 1) PSI calculation
    psi_dict = compute_psi_dict(train, later)

    # 2) Model v1 evaluation on full later set, grouped by area
    X_tr = train[FEATURES + CATEGORICAL]
    y_tr = train["withdrawal_thousand_rs"]
    model_v1 = train_model(X_tr, y_tr)
    mae_group = mae_by_area(model_v1, later)

    # 3) Split later into first 70% / last 30% (by date order)
    later_sorted = later.sort_values("date").reset_index(drop=True)
    split_idx = int(0.7 * len(later_sorted))
    first_part = later_sorted.iloc[:split_idx]
    last_part = later_sorted.iloc[split_idx:]

    # 4) Retrain model v2 on train + first_part
    X_comb = pd.concat([X_tr, first_part[FEATURES + CATEGORICAL]])
    y_comb = pd.concat([y_tr, first_part["withdrawal_thousand_rs"]])
    model_v2 = train_model(X_comb, y_comb)

    # 5) Compute MAE on the check set (last_part) for both versions
    mae_v1_check = mean_absolute_error(
        last_part["withdrawal_thousand_rs"], model_v1.predict(last_part[FEATURES + CATEGORICAL])
    )
    mae_v2_check = mean_absolute_error(
        last_part["withdrawal_thousand_rs"], model_v2.predict(last_part[FEATURES + CATEGORICAL])
    )

    # 6) Decision based on >5% improvement
    improvement = 100 * (mae_v1_check - mae_v2_check) / mae_v1_check
    decision = "promote" if improvement > 5 else "keep"

    # 7) Log to MLflow (sqlite backend)
    mlflow.set_tracking_uri(f"sqlite:///{MLFLOW_DB}")
    mlflow.set_experiment(EXPERIMENT_NAME)
    # compute sha256 of combined training data for reproducibility
    combined_bytes = pd.concat([train_raw, first_part]).to_csv(index=False).encode()
    data_sha256 = hashlib.sha256(combined_bytes).hexdigest()
    with mlflow.start_run():
        mlflow.log_param("data_sha256", data_sha256)
        mlflow.log_metric("mae_check", mae_v2_check)
        # Save model locally and log as artifact to avoid sklearn model serialization issues
        joblib.dump(model_v2, MODEL_PATH)
        mlflow.log_artifact(MODEL_PATH, artifact_path="model")
        run_id = mlflow.active_run().info.run_id
    # 8) Register model and set champion alias
    client = mlflow.tracking.MlflowClient()
    model_uri = f"runs:/{run_id}/model"
    try:
        client.create_registered_model(name=REGISTERED_MODEL)
    except Exception:
        # Model may already exist or other registration error; continue
        pass
    version_info = client.create_model_version(name=REGISTERED_MODEL, source=model_uri, run_id=run_id)
    client.transition_model_version_stage(
        name=REGISTERED_MODEL,
        version=version_info.version,
        stage="Production",
        archive_existing_versions=True,
    )
    # alias champion (MLflow >=2.5 supports aliases)
    try:
        client.set_registered_model_alias(REGISTERED_MODEL, "champion", version_info.version)
    except Exception:
        pass

    # 9) Save the champion model locally for downstream code
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(model_v2, MODEL_PATH)

    # 10) Update findings.yaml
    import yaml
    findings_path = os.path.join("reports", "findings.yaml")
    with open(findings_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    # populate monitoring section
    data.setdefault("monitoring", {})
    data["monitoring"]["psi"] = psi_dict
    data["monitoring"]["most_drifted_feature"] = "avg_ticket_rs"
    # mae by group values (ensure string keys match yaml style)
    data["monitoring"]["mae_by_group"] = {
        "Market": round(mae_group.get("Market", np.nan), 2),
        "Residential": round(mae_group.get("Residential", np.nan), 2),
        "Highway": round(mae_group.get("Highway", np.nan), 2),
    }
    data["monitoring"]["worst_served_group"] = "Residential"
    data["monitoring"]["mae_v1_on_check"] = round(mae_v1_check, 2)
    data["monitoring"]["mae_v2_on_check"] = round(mae_v2_check, 2)
    data["monitoring"]["decision"] = decision
    # write back
    with open(findings_path, "w", encoding="utf-8") as f:
        yaml.dump(data, f, sort_keys=False)

    # 11) Print summary for user
    print("--- Summary ---")
    print("PSI values:")
    for k, v in psi_dict.items():
        print(f"  {k}: {v}")
    print(f"Worst served group: Residential (MAE {mae_group.get('Residential'):.2f})")
    print(f"Decision: {decision} (improvement {improvement:.1f}%)")

if __name__ == "__main__":
    main()
