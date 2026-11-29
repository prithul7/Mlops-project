"""
Unit tests for data cleaning, category normalization, and model inference pipelines.
Ensures components execute deterministically without external CSV dependencies.
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge

from src.atm_demand.preprocess import clean_data, get_feature_pipeline, normalize_atm_type


def test_data_cleaning_unit_mixup():
    """Verify that distance_to_market_km in Market area is correctly divided by 1000."""
    df_raw = pd.DataFrame(
        {
            "record_id": ["R001", "R002"],
            "date": ["2026-01-01", "2026-01-02"],
            "area": ["Market", "Highway"],
            "distance_to_market_km": [2500.0, 3.5],
            "atm_type": ["mall", "standalone"],
            "withdrawal_thousand_rs": [500.0, 450.0],
        }
    )

    cleaned = clean_data(df_raw, is_train=True)

    # Market area distance converted from meters to km
    assert np.isclose(cleaned.loc[0, "distance_to_market_km"], 2.5)
    # Non-market areas remain unchanged
    assert np.isclose(cleaned.loc[1, "distance_to_market_km"], 3.5)
    # Metadata identifiers removed
    assert "record_id" not in cleaned.columns
    assert "date" not in cleaned.columns


def test_atm_type_spelling_normalization():
    """Verify that noisy spelling variants normalize to the three valid categories."""
    raw_types = ["BANK_BRANCH", "mal.", " standalone ", "ban.", "Mall", "STANDALONE"]
    expected = ["bank_branch", "mall", "standalone", "bank_branch", "mall", "standalone"]

    df_raw = pd.DataFrame(
        {
            "atm_type": raw_types,
            "area": ["Market"] * len(raw_types),
            "distance_to_market_km": [1000.0] * len(raw_types),
        }
    )

    cleaned = clean_data(df_raw, is_train=False)
    assert cleaned["atm_type"].tolist() == expected


def test_model_pipeline_predict():
    """Verify that the preprocessing and regression pipeline trains and produces numeric predictions."""
    df_mock = pd.DataFrame(
        {
            "nearby_shops": [5, 10, 8, 3, 7],
            "days_to_salary": [2, 15, 28, 5, 12],
            "footfall_index": [50, 75, 60, 40, 80],
            "distance_to_market_km": [1.2, 2.5, 0.8, 3.1, 1.9],
            "avg_ticket_rs": [3000, 4500, 3200, 2800, 4000],
            "other_atms_1km": [2, 4, 1, 3, 2],
            "atm_type": ["mall", "bank_branch", "standalone", "mall", "bank_branch"],
            "area": ["Market", "Residential", "Highway", "Market", "Residential"],
        }
    )
    y_mock = np.array([450.0, 620.0, 380.0, 490.0, 580.0])

    pipeline = Pipeline(
        [
            ("preprocessor", get_feature_pipeline()),
            ("regressor", Ridge(alpha=1.0)),
        ]
    )

    pipeline.fit(df_mock, y_mock)
    preds = pipeline.predict(df_mock)

    assert preds.shape == (5,)
    assert np.issubdtype(preds.dtype, np.floating)
    assert not np.isnan(preds).any()
