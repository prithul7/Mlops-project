"""
Data preprocessing and feature engineering for ATM cash demand prediction.
Handles unit normalization, category cleaning, outlier/typo correction,
and scikit-learn feature transformation pipelines.
"""

import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder


def normalize_atm_type(val: str) -> str:
    """Normalize noisy ATM type strings to standardized categories."""
    if not isinstance(val, str):
        return val
    s = val.strip().lower()
    s = s.replace(".", "").replace("_", " ")
    if s.startswith("ban") or "bank" in s:
        return "bank_branch"
    elif s.startswith("mal") or "mall" in s:
        return "mall"
    elif s.startswith("sta") or "stand" in s:
        return "standalone"
    return s


def clean_data(df: pd.DataFrame, is_train: bool = True) -> pd.DataFrame:
    """
    Cleans raw dataset records:
    1. Fixes unit mixup in distance_to_market_km for Market area (meters -> km).
    2. Normalizes noisy atm_type string categories into ['mall', 'standalone', 'bank_branch'].
    3. Corrects 10x target typographical errors if is_train is True.
    4. Drops non-feature metadata columns (record_id, date).
    """
    df = df.copy()

    # 1. Unit mixup correction: Market area distance is in meters instead of km
    if "distance_to_market_km" in df.columns and "area" in df.columns:
        market_mask = df["area"] == "Market"
        df.loc[market_mask, "distance_to_market_km"] = (
            df.loc[market_mask, "distance_to_market_km"] / 1000.0
        )

    # 2. Category normalization for atm_type
    if "atm_type" in df.columns:
        df["atm_type"] = df["atm_type"].apply(normalize_atm_type)

    # 3. Target typo correction on training data (values >= 2000 typed with extra 0)
    if is_train and "withdrawal_thousand_rs" in df.columns:
        typo_mask = df["withdrawal_thousand_rs"] >= 2000.0
        df.loc[typo_mask, "withdrawal_thousand_rs"] = (
            df.loc[typo_mask, "withdrawal_thousand_rs"] / 10.0
        )

    # 4. Remove metadata identifier columns
    drop_cols = [c for c in ["record_id", "date"] if c in df.columns]
    if drop_cols:
        df = df.drop(columns=drop_cols)

    return df


def get_feature_pipeline() -> ColumnTransformer:
    """
    Constructs a ColumnTransformer preprocessor:
    - StandardScaler for numeric features
    - OneHotEncoder for categorical features (atm_type, area)
    """
    numeric_features = [
        "nearby_shops",
        "days_to_salary",
        "footfall_index",
        "distance_to_market_km",
        "avg_ticket_rs",
        "other_atms_1km",
    ]
    categorical_features = ["atm_type", "area"]

    numeric_transformer = StandardScaler()
    categorical_transformer = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )
    return preprocessor
