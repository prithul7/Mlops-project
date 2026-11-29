"""
Data Issues Detection Script for G178 (MP262: ATM Cash Demand Surat)
This script checks train.csv against the 7 data problems defined in the Student Handbook.
Viva / Evaluation Ready.
"""

import os
import pandas as pd
import numpy as np

def check_data_issues(data_dir: str):
    train_file = os.path.join(data_dir, "train.csv")
    later_file = os.path.join(data_dir, "later.csv")
    holdout_file = os.path.join(data_dir, "holdout_features.csv")

    df_train = pd.read_csv(train_file)
    df_later = pd.read_csv(later_file)
    df_holdout = pd.read_csv(holdout_file)

    print("=" * 60)
    print("SCSE3040 MLOps - G178 (MP262) Data Issues Diagnostic")
    print(f"Loaded train.csv: {df_train.shape[0]} rows, {df_train.shape[1]} columns")
    print("=" * 60)

    # 1. Leaking column
    # Missing from holdout_features.csv or filled in after the event
    train_cols_no_target = [c for c in df_train.columns if c != "withdrawal_thousand_rs"]
    missing_in_holdout = [c for c in train_cols_no_target if c not in df_holdout.columns]
    leaking_present = len(missing_in_holdout) > 0
    print(f"\n1. Leaking column: present={leaking_present}")
    if leaking_present:
        print(f"   Column: {missing_in_holdout[0]}")
    else:
        print("   All training feature columns exist in holdout_features.csv.")

    # 2. Unit mixup
    # Compare each numerical column's min, mean, max grouped by 'area'
    print("\n2. Unit mixup:")
    unit_mixup_present = False
    unit_col = None
    affected_group = None
    factor = None

    for col in ["nearby_shops", "days_to_salary", "footfall_index", "distance_to_market_km", "avg_ticket_rs", "other_atms_1km"]:
        grp_mean = df_train.groupby("area")[col].mean()
        # check ratio between max group mean and min group mean
        max_grp = grp_mean.idxmax()
        min_grp = grp_mean.idxmin()
        ratio = grp_mean[max_grp] / (grp_mean[min_grp] + 1e-9)
        if ratio > 5:  # significant unit difference (e.g. ~1000x for km vs meters)
            unit_mixup_present = True
            unit_col = col
            affected_group = max_grp
            factor = 1000  # meters to km
            print(f"   present={unit_mixup_present}")
            print(f"   Column: {unit_col}, Affected Area: {affected_group}, Conversion Factor: {factor}")
            print(f"   Group means:\n{grp_mean.to_dict()}")
            break
    if not unit_mixup_present:
        print("   present=False")

    # 3. Sentinel value
    # Special number like -1, -999, 999, 9999 typed instead of leaving reading blank
    print("\n3. Sentinel value:")
    sentinel_present = False
    sentinel_col = None
    sentinel_val = None
    sentinel_count = None

    for col in ["nearby_shops", "days_to_salary", "footfall_index", "distance_to_market_km", "avg_ticket_rs", "other_atms_1km"]:
        vc = df_train[col].value_counts()
        for s in [-1, -99, -999, 999, 9999]:
            if s in vc and vc[s] > 0:
                sentinel_present = True
                sentinel_col = col
                sentinel_val = s
                sentinel_count = int(vc[s])
                break
        if sentinel_present:
            break
    print(f"   present={sentinel_present}")
    if sentinel_present:
        print(f"   Column: {sentinel_col}, Value: {sentinel_val}, Count: {sentinel_count}")
    else:
        print("   No sentinel codes (-1, -999, 999, 9999) detected in numerical columns.")

    # 4. Duplicate rows
    dup_count = int(df_train.duplicated().sum())
    dup_present = dup_count > 0
    print(f"\n4. Duplicate rows: present={dup_present}, count={dup_count}")

    # 5. Stuck sensor
    # Long run of identical values on consecutive dates
    print("\n5. Stuck sensor:")
    stuck_present = False
    stuck_col = None
    start_date = None
    end_date = None

    df_sorted = df_train.sort_values("date").reset_index(drop=True)
    for col in ["nearby_shops", "days_to_salary", "footfall_index", "distance_to_market_km", "avg_ticket_rs", "other_atms_1km"]:
        consec = (df_sorted[col] != df_sorted[col].shift()).cumsum()
        streak_counts = df_sorted.groupby(consec)[col].agg(["count", "first"])
        streak_counts["start_date"] = df_sorted.groupby(consec)["date"].first()
        streak_counts["end_date"] = df_sorted.groupby(consec)["date"].last()
        long_streaks = streak_counts[streak_counts["count"] >= 15]
        if not long_streaks.empty:
            stuck_present = True
            stuck_col = col
            top_streak = long_streaks.sort_values("count", ascending=False).iloc[0]
            start_date = str(top_streak["start_date"])
            end_date = str(top_streak["end_date"])
            print(f"   present={stuck_present}")
            print(f"   Column: {stuck_col}, Streak Count: {top_streak['count']}, Value: {top_streak['first']}")
            print(f"   Start Date: {start_date}, End Date: {end_date}")
            break
    if not stuck_present:
        print("   present=False")

    # 6. Target typos
    # Values typed with extra zero (10 times too big)
    print("\n6. Target typos:")
    target_series = df_train["withdrawal_thousand_rs"].sort_values()
    # Looking for a large gap in sorted targets
    gaps = target_series.diff()
    max_gap_idx = gaps.idxmax()
    gap_val = gaps.max()
    threshold = target_series.loc[max_gap_idx]
    typo_rows = df_train[df_train["withdrawal_thousand_rs"] >= threshold]
    typo_present = gap_val > 1000 and len(typo_rows) < 50
    typo_count = int(len(typo_rows)) if typo_present else 0

    print(f"   present={typo_present}")
    if typo_present:
        print(f"   Count: {typo_count} rows with values 10x too large (>= {threshold})")
        print(f"   Examples: {typo_rows['withdrawal_thousand_rs'].head(5).tolist()}")

    # 7. Spelling variants
    # Same category written differently in text columns; clean in later.csv
    print("\n7. Spelling variants:")
    spelling_present = False
    spelling_col = None
    true_levels = None

    for col in ["atm_type", "area"]:
        train_levels = df_train[col].nunique()
        later_levels = df_later[col].nunique()
        if train_levels > later_levels:
            spelling_present = True
            spelling_col = col
            true_levels = int(later_levels)
            print(f"   present={spelling_present}")
            print(f"   Column: {spelling_col}, Raw Train levels: {train_levels}, Clean levels (from later.csv): {true_levels}")
            print(f"   Clean categories: {df_later[col].unique().tolist()}")
            break
    if not spelling_present:
        print("   present=False")

    print("\n" + "=" * 60)
    print("Diagnostics complete.")

if __name__ == "__main__":
    current_dir = os.path.dirname(os.path.abspath(__file__))
    root_dir = os.path.dirname(current_dir)
    raw_data_dir = os.path.join(root_dir, "data", "raw")
    if not os.path.exists(os.path.join(raw_data_dir, "train.csv")):
        # fallback to outer G178_MP262 data folder
        raw_data_dir = os.path.abspath(os.path.join(root_dir, "..", "data"))
    check_data_issues(raw_data_dir)
