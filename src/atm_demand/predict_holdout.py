"""
Holdout prediction script for ATM cash demand.

Loads the champion model from models/model.joblib, preprocesses the
holdout feature set using clean_data(), generates one prediction per
record, and writes predictions/holdout_predictions.csv.

Columns in output: record_id, prediction
"""

import os
import sys
import pathlib

import joblib
import pandas as pd

from src.atm_demand.preprocess import clean_data

HOLDOUT_PATH = "data/raw/holdout_features.csv"
MODEL_PATH = "models/model.joblib"
OUTPUT_PATH = "predictions/holdout_predictions.csv"

FEATURES = [
    "nearby_shops",
    "days_to_salary",
    "footfall_index",
    "distance_to_market_km",
    "avg_ticket_rs",
    "other_atms_1km",
]
CATEGORICAL = ["atm_type", "area"]


def main() -> None:
    # Validate inputs
    if not os.path.exists(MODEL_PATH):
        sys.exit(f"Champion model not found at {MODEL_PATH}. Train the model first.")

    if not os.path.exists(HOLDOUT_PATH):
        sys.exit(f"Holdout features file not found at {HOLDOUT_PATH}.")

    # Load champion model pipeline
    print(f"Loading champion model from {MODEL_PATH} ...")
    model = joblib.load(MODEL_PATH)

    # Load raw holdout features
    df_raw = pd.read_csv(HOLDOUT_PATH)
    record_ids = df_raw["record_id"].copy()
    n_records = len(df_raw)
    print(f"Loaded {n_records} holdout records from {HOLDOUT_PATH}")

    # Preprocess: clean_data with is_train=False preserves record_id/date
    df_clean = clean_data(df_raw, is_train=False)

    # Select feature columns the pipeline expects
    X = df_clean[FEATURES + CATEGORICAL]

    # Generate predictions
    preds = model.predict(X)
    print(f"Generated {len(preds)} predictions. Range: [{preds.min():.2f}, {preds.max():.2f}]")

    # Build output DataFrame
    output_df = pd.DataFrame({"record_id": record_ids, "prediction": preds})

    if len(output_df) != 250:
        sys.exit(f"Expected 250 prediction rows, got {len(output_df)}. Aborting.")

    # Save to CSV
    out_dir = pathlib.Path(OUTPUT_PATH).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    output_df.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved {len(output_df)} predictions to {OUTPUT_PATH}")

    # Verify row count
    written = sum(1 for _ in open(OUTPUT_PATH)) - 1  # subtract header row
    print(f"Verification: {written} data rows + 1 header = {written + 1} lines total in file")
    if written != 250:
        sys.exit(f"Row count mismatch: expected 250, wrote {written}.")
    print("Holdout predictions complete.")


if __name__ == "__main__":
    main()
