#!/usr/bin/env python
"""
Audit dataset cleaning counts for Manuscript 645.
The WSN-DS processing order mirrors run_stage2.py:
1) drop exact duplicate rows across all original columns;
2) remove every row belonging to a feature-identical group with >1 target label.
The UAVIDS-2025 exact-duplicate count mirrors load_uav() in run_stage2.py.
An additional feature-conflict diagnostic is reported for UAVIDS-2025 only;
it is diagnostic and is NOT removed by the current load_uav() function.
"""

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
WSN_FILE = ROOT / "WSN-DS.csv"
UAV_FILE = ROOT / "UAVIDS-2025.csv"


def read_csv_checked(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    df = pd.read_csv(path, low_memory=False)
    df.columns = [str(c).strip() for c in df.columns]
    return df


def conflict_audit(X: pd.DataFrame, y: pd.Series):
    """Count feature-identical groups carrying more than one target label."""
    tmp = X.copy()
    tmp["_target_"] = y.astype(str).to_numpy()

    if X.shape[1] == 0:
        raise ValueError("No predictor columns remain for conflict audit.")

    nunique = tmp.groupby(list(X.columns), dropna=False)["_target_"].nunique()
    conflict_keys = nunique[nunique > 1].index

    if len(conflict_keys):
        row_keys = pd.MultiIndex.from_frame(X[list(X.columns)])
        mask = row_keys.isin(conflict_keys)
        conflict_rows = int(mask.sum())
    else:
        mask = pd.Series(False, index=X.index)
        conflict_rows = 0

    return int(len(conflict_keys)), conflict_rows, mask


def audit_wsn():
    print("\n" + "=" * 72)
    print("WSN-DS CLEANING AUDIT")
    print("=" * 72)

    df = read_csv_checked(WSN_FILE)
    original_rows = len(df)
    target = "Attack type"
    if target not in df.columns:
        raise ValueError(
            f"Target column '{target}' not found. Actual columns: {df.columns.tolist()}"
        )

    df = df.drop_duplicates().copy()
    exact_duplicates_removed = original_rows - len(df)

    excluded = [c for c in ["id", "who CH"] if c in df.columns]
    X = df.drop(columns=[target] + excluded)
    y = df[target].astype(str)

    conflict_groups, conflict_rows, conflict_mask = conflict_audit(X, y)
    X_final = X.loc[~conflict_mask].copy()
    y_final = y.loc[~conflict_mask].copy()

    total_removed = exact_duplicates_removed + conflict_rows

    print(f"Original records:                         {original_rows:,}")
    print(f"Exact duplicate rows removed:             {exact_duplicates_removed:,}")
    print(f"Records after exact-duplicate removal:    {len(df):,}")
    print(f"Feature-identical groups with label conflict: {conflict_groups:,}")
    print(f"Rows excluded due to conflicting labels:  {conflict_rows:,}")
    print(f"Final retained records:                   {len(X_final):,}")
    print(f"Total rows removed by these two steps:     {total_removed:,}")
    print(f"Columns excluded from predictors:         {excluded}")
    print(f"Number of predictor features:             {len(X_final.columns)}")
    print("\nWSN-DS predictor feature names (after exclusions):")
    for i, name in enumerate(X_final.columns, start=1):
        print(f"{i:2d}. {name}")

    return {
        "dataset": "WSN-DS",
        "original_records": original_rows,
        "exact_duplicates_removed": exact_duplicates_removed,
        "conflicting_feature_label_groups": conflict_groups,
        "conflicting_label_rows_excluded": conflict_rows,
        "final_retained_records": len(X_final),
        "total_removed": total_removed,
        "excluded_columns": "; ".join(excluded),
        "predictor_feature_count": len(X_final.columns),
        "predictor_features": "; ".join(map(str, X_final.columns)),
    }


def audit_uav():
    print("\n" + "=" * 72)
    print("UAVIDS-2025 CLEANING AUDIT")
    print("=" * 72)

    df = read_csv_checked(UAV_FILE)
    original_rows = len(df)
    target = "label"
    if target not in df.columns:
        raise ValueError(
            f"Target column '{target}' not found. Actual columns: {df.columns.tolist()}"
        )

    df = df.drop_duplicates().copy()
    exact_duplicates_removed = original_rows - len(df)

    excluded = [
        c for c in ["FlowID", "SrcAddr", "DstAddr", "Protocol"]
        if c in df.columns
    ]
    X = df.drop(columns=[target] + excluded)
    y = df[target].astype(str)

    # Additional diagnostic only: load_uav() does not remove these rows.
    conflict_groups, conflict_rows, _ = conflict_audit(X, y)

    print(f"Original records:                         {original_rows:,}")
    print(f"Exact duplicate rows removed:             {exact_duplicates_removed:,}")
    print(f"Records retained by current exact-dedup step: {len(df):,}")
    print(f"Feature-identical groups with label conflict (diagnostic): {conflict_groups:,}")
    print(f"Rows in those feature-conflict groups (diagnostic):         {conflict_rows:,}")
    print(f"Columns excluded from predictors:         {excluded}")
    print(f"Number of predictor features:             {len(X.columns)}")
    print("\nUAVIDS-2025 predictor feature names after current exclusions:")
    for i, name in enumerate(X.columns, start=1):
        print(f"{i:2d}. {name}")

    return {
        "dataset": "UAVIDS-2025",
        "original_records": original_rows,
        "exact_duplicates_removed": exact_duplicates_removed,
        "conflicting_feature_label_groups_diagnostic": conflict_groups,
        "conflicting_label_rows_diagnostic": conflict_rows,
        "records_retained_after_exact_dedup": len(df),
        "excluded_columns": "; ".join(excluded),
        "predictor_feature_count": len(X.columns),
        "predictor_features": "; ".join(map(str, X.columns)),
    }


def main():
    print("Dataset folder:", ROOT)
    wsn = audit_wsn()
    uav = audit_uav()

    output = ROOT / "dataset_cleaning_audit_results.csv"
    pd.DataFrame([wsn, uav]).to_csv(output, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 72)
    print("AUDIT FINISHED")
    print("Summary saved to:", output)
    print("Please send the complete CMD output or the generated CSV.")
    print("=" * 72)


if __name__ == "__main__":
    main()
