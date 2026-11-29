"""
Model training and experiment tracking pipeline for ATM cash demand.
Trains multiple regressor candidates, tracks runs with MLflow, registers
the champion model, and serializes the production pipeline.
"""

import os
import re
import hashlib
import yaml
import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient

from src.atm_demand.preprocess import clean_data, get_feature_pipeline


def compute_file_sha256(filepath: str) -> str:
    """Compute the SHA256 checksum of a file."""
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(8192):
            hasher.update(chunk)
    return hasher.hexdigest()


def update_findings_tracking(
    findings_path: str,
    experiment_name: str,
    best_run_id: str,
    registered_model_name: str,
    champion_version: str,
) -> None:
    """Update the tracking section of findings.yaml while preserving formatting and comments."""
    if not os.path.exists(findings_path):
        return

    with open(findings_path, "r", encoding="utf-8") as f:
        content = f.read()

    content = re.sub(r"experiment_name:\s*.*", f'experiment_name: "{experiment_name}"', content)
    content = re.sub(
        r"best_run_id:\s*.*",
        f'best_run_id: "{best_run_id}"        # the MLflow run id of your v1 model',
        content,
    )
    content = re.sub(
        r"registered_model_name:\s*.*",
        f'registered_model_name: "{registered_model_name}"',
        content,
    )
    content = re.sub(
        r"champion_version:\s*.*",
        f'champion_version: "{champion_version}"',
        content,
    )

    with open(findings_path, "w", encoding="utf-8") as f:
        f.write(content)


def main():
    # Load configuration
    params_path = "params.yaml"
    with open(params_path, "r", encoding="utf-8") as f:
        params = yaml.safe_load(f)

    train_path = params["raw_data"]["train_path"]
    target_col = params["training"]["target_col"]
    test_size = params["training"]["test_size"]
    random_state = params["training"]["random_state"]
    experiment_name = params["training"]["experiment_name"]
    registered_model_name = params["training"]["registered_model_name"]
    model_save_path = params["training"]["model_save_path"]

    # Compute data hash fingerprint
    data_sha256 = compute_file_sha256(train_path)
    print(f"Dataset SHA256 fingerprint: {data_sha256}")

    # Load and clean training data
    df_raw = pd.read_csv(train_path)
    df_clean = clean_data(df_raw, is_train=True)

    X = df_clean.drop(columns=[target_col])
    y = df_clean[target_col]

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    # Configure MLflow SQLite tracking
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(experiment_name)

    candidate_models = [
        {
            "name": "Ridge",
            "model": Ridge(alpha=1.0),
            "params": {"model_type": "Ridge", "alpha": 1.0},
        },
        {
            "name": "RandomForest",
            "model": RandomForestRegressor(
                n_estimators=100, max_depth=8, random_state=random_state
            ),
            "params": {
                "model_type": "RandomForestRegressor",
                "n_estimators": 100,
                "max_depth": 8,
                "random_state": random_state,
            },
        },
        {
            "name": "GradientBoosting",
            "model": GradientBoostingRegressor(
                n_estimators=100,
                learning_rate=0.08,
                max_depth=4,
                random_state=random_state,
            ),
            "params": {
                "model_type": "GradientBoostingRegressor",
                "n_estimators": 100,
                "learning_rate": 0.08,
                "max_depth": 4,
                "random_state": random_state,
            },
        },
    ]

    run_results = []

    print("\nStarting MLflow experiment runs...")
    for candidate in candidate_models:
        model_name = candidate["name"]
        regressor = candidate["model"]
        model_params = candidate["params"]

        pipeline = Pipeline(
            [
                ("preprocessor", get_feature_pipeline()),
                ("regressor", regressor),
            ]
        )

        with mlflow.start_run(run_name=model_name) as run:
            run_id = run.info.run_id

            # Log required metadata and hyperparameters
            mlflow.log_param("data_sha256", data_sha256)
            mlflow.log_param("test_size", test_size)
            mlflow.log_param("random_state", random_state)
            for p_name, p_val in model_params.items():
                mlflow.log_param(p_name, p_val)

            # Train pipeline
            pipeline.fit(X_train, y_train)

            # Evaluate
            train_preds = pipeline.predict(X_train)
            val_preds = pipeline.predict(X_val)

            train_mae = float(mean_absolute_error(y_train, train_preds))
            val_mae = float(mean_absolute_error(y_val, val_preds))

            mlflow.log_metric("train_mae", train_mae)
            mlflow.log_metric("val_mae", val_mae)

            # Log pipeline artifact
            mlflow.sklearn.log_model(
                sk_model=pipeline,
                artifact_path="model",
                serialization_format="cloudpickle",
            )

            print(
                f"Run [{model_name}] (ID: {run_id}) -> Train MAE: {train_mae:.4f}, Val MAE: {val_mae:.4f}"
            )

            run_results.append(
                {
                    "run_id": run_id,
                    "model_name": model_name,
                    "val_mae": val_mae,
                    "pipeline": pipeline,
                }
            )

    # Select best run by validation MAE
    best_candidate = min(run_results, key=lambda x: x["val_mae"])
    best_run_id = best_candidate["run_id"]
    best_pipeline = best_candidate["pipeline"]
    best_val_mae = best_candidate["val_mae"]
    best_name = best_candidate["model_name"]

    print("\n" + "=" * 60)
    print(f"Best Candidate Model: {best_name}")
    print(f"Run ID: {best_run_id}")
    print(f"Validation MAE: {best_val_mae:.4f}")
    print("=" * 60)

    # Register model in MLflow Model Registry
    model_uri = f"runs:/{best_run_id}/model"
    reg_model = mlflow.register_model(model_uri=model_uri, name=registered_model_name)
    champion_version = str(reg_model.version)

    # Set champion alias
    client = MlflowClient()
    client.set_registered_model_alias(
        name=registered_model_name, alias="champion", version=champion_version
    )
    print(
        f"Registered model '{registered_model_name}' version {champion_version} with alias '@champion'"
    )

    # Persist champion pipeline to models directory
    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
    joblib.dump(best_pipeline, model_save_path)
    print(f"Saved champion pipeline to {model_save_path}")

    # Update findings.yaml tracking section
    findings_path = "reports/findings.yaml"
    update_findings_tracking(
        findings_path=findings_path,
        experiment_name=experiment_name,
        best_run_id=best_run_id,
        registered_model_name=registered_model_name,
        champion_version=champion_version,
    )
    print(f"Updated {findings_path} with tracking parameters.")


if __name__ == "__main__":
    main()
