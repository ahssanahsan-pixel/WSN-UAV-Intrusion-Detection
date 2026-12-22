#!/usr/bin/env python3
"""
Stage 2 classical baselines: Logistic Regression, Decision Tree, Linear SVM.
Uses the same data cleaning, 70/15/15 stratified split and five seeds
as run_stage2.py. Does not modify or rerun RF/XGBoost results.
"""
import argparse
import json
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    classification_report, confusion_matrix
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import LinearSVC

SEEDS_DEFAULT = "17,29,43,71,101"
TEST_SIZE = 0.15
VAL_SIZE_FROM_REMAINDER = 0.17647058823529413


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)


def load_wsn(path):
    df = pd.read_csv(path)
    df.columns = [str(c).strip() for c in df.columns]
    target = "Attack type"
    if target not in df.columns:
        raise ValueError(f"Expected target '{target}'. Columns: {df.columns.tolist()}")
    before = len(df)
    df = df.drop_duplicates().copy()
    duplicates_removed = before - len(df)
    drop_cols = [c for c in ["id", "who CH"] if c in df.columns]
    X = df.drop(columns=[target] + drop_cols)
    y = df[target].astype(str)

    # Remove all feature-identical rows when their labels conflict.
    tmp = X.copy()
    tmp["_target_"] = y.values
    nunique = tmp.groupby(list(X.columns), dropna=False)["_target_"].nunique()
    ambiguous_keys = nunique[nunique > 1].index
    ambiguous_rows = 0
    if len(ambiguous_keys):
        row_keys = pd.MultiIndex.from_frame(X[list(X.columns)])
        mask = row_keys.isin(ambiguous_keys)
        ambiguous_rows = int(mask.sum())
        X, y = X.loc[~mask].copy(), y.loc[~mask].copy()

    audit = {
        "dataset": "WSN-DS",
        "exact_duplicates_removed": int(duplicates_removed),
        "ambiguous_feature_label_rows_excluded": ambiguous_rows,
        "excluded_columns": drop_cols,
        "predictor_columns": X.columns.tolist()
    }
    return X, y, audit


def load_uav(path, remove_ports=False):
    df = pd.read_csv(path)
    df.columns = [str(c).strip() for c in df.columns]
    target = "label"
    if target not in df.columns:
        raise ValueError(f"Expected target '{target}'. Columns: {df.columns.tolist()}")
    before = len(df)
    df = df.drop_duplicates().copy()
    drop_cols = [c for c in ["FlowID", "SrcAddr", "DstAddr", "Protocol"] if c in df.columns]
    if remove_ports:
        drop_cols += [c for c in ["SrcPort", "DstPort"] if c in df.columns]
    X = df.drop(columns=[target] + drop_cols)
    y = df[target].astype(str)
    audit = {
        "dataset": "UAVIDS-2025",
        "exact_duplicates_removed": int(before - len(df)),
        "ambiguous_feature_label_rows_excluded": 0,
        "excluded_columns": drop_cols,
        "predictor_columns": X.columns.tolist()
    }
    return X, y, audit


def split_data(X, y, seed):
    X_tv, X_test, y_tv, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=seed, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_tv, y_tv, test_size=VAL_SIZE_FROM_REMAINDER,
        random_state=seed, stratify=y_tv
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def numeric_impute(X_train, X_val, X_test):
    def to_num(frame):
        return frame.apply(pd.to_numeric, errors="coerce").replace(
            [np.inf, -np.inf], np.nan
        )

    tr, va, te = to_num(X_train), to_num(X_val), to_num(X_test)
    keep = tr.columns[tr.notna().any(axis=0)]
    tr, va, te = tr[keep], va[keep], te[keep]
    if len(keep) == 0:
        raise ValueError("No numeric predictor columns remain after cleaning.")
    imputer = SimpleImputer(strategy="median")
    A = imputer.fit_transform(tr)
    B = imputer.transform(va)
    C = imputer.transform(te)
    return A, B, C, imputer, keep.tolist()


def metric_dict(y_true, pred, class_ids, class_names):
    pma, rma, fma, _ = precision_recall_fscore_support(
        y_true, pred, average="macro", zero_division=0
    )
    pwe, rwe, fwe, _ = precision_recall_fscore_support(
        y_true, pred, average="weighted", zero_division=0
    )
    report = classification_report(
        y_true, pred, labels=class_ids, target_names=class_names,
        output_dict=True, zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "macro_precision": float(pma),
        "macro_recall": float(rma),
        "macro_f1": float(fma),
        "weighted_precision": float(pwe),
        "weighted_recall": float(rwe),
        "weighted_f1": float(fwe),
        "classification_report": report,
        "confusion_matrix": confusion_matrix(
            y_true, pred, labels=class_ids
        ).tolist(),
        "class_names": class_names
    }


def build_models(seed):
    return {
        "LogisticRegression": LogisticRegression(
            C=1.0, solver="lbfgs", max_iter=3000,
            class_weight="balanced", random_state=seed
        ),
        "DecisionTree": DecisionTreeClassifier(
            criterion="gini", splitter="best", max_depth=None,
            min_samples_split=2, min_samples_leaf=1,
            class_weight="balanced", random_state=seed
        ),
        # LinearSVC is used instead of kernel SVC because UAVIDS has ~122k rows.
        "LinearSVM": LinearSVC(
            C=1.0, class_weight="balanced", max_iter=10000,
            dual="auto", random_state=seed
        )
    }


def run_experiment(dataset, variant, X, y, audit, out_dir, seeds):
    exp_dir = Path(out_dir) / dataset / variant
    exp_dir.mkdir(parents=True, exist_ok=True)

    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    class_ids = list(range(len(le.classes_)))
    class_names = le.classes_.tolist()
    rows = []

    for seed in seeds:
        print(f"[{dataset}/{variant}] seed={seed}", flush=True)
        set_seed(seed)
        Xtr, Xval, Xte, ytr, yval, yte = split_data(X, y_enc, seed)
        A, B, C, imputer, used_features = numeric_impute(Xtr, Xval, Xte)

        # Fit scaling on training data only; tree receives unscaled values.
        scaler = StandardScaler()
        A_scaled = scaler.fit_transform(A)
        C_scaled = scaler.transform(C)

        for model_name, model in build_models(seed).items():
            if model_name == "DecisionTree":
                model.fit(A, ytr)
                pred = model.predict(C)
                saved_scaler = None
            else:
                model.fit(A_scaled, ytr)
                pred = model.predict(C_scaled)
                saved_scaler = scaler

            result = metric_dict(yte, pred, class_ids, class_names)
            result.update({
                "dataset": dataset,
                "variant": variant,
                "model": model_name,
                "seed": int(seed),
                "train_rows": int(len(ytr)),
                "validation_rows": int(len(yval)),
                "test_rows": int(len(yte)),
                "features_used": used_features,
                "svm_type": "linear" if model_name == "LinearSVM" else None
            })

            with open(
                exp_dir / f"{model_name}_seed_{seed}.json",
                "w", encoding="utf-8"
            ) as f:
                json.dump(result, f, ensure_ascii=False, indent=2)

            joblib.dump({
                "model": model,
                "imputer": imputer,
                "scaler": saved_scaler,
                "label_encoder": le,
                "feature_columns": used_features,
                "seed": seed,
                "model_name": model_name
            }, exp_dir / f"{model_name}_seed_{seed}.joblib")
            rows.append(result)

    summary = pd.DataFrame([{
        "dataset": r["dataset"],
        "variant": r["variant"],
        "model": r["model"],
        "seed": r["seed"],
        "accuracy": r["accuracy"],
        "macro_precision": r["macro_precision"],
        "macro_recall": r["macro_recall"],
        "macro_f1": r["macro_f1"],
        "weighted_f1": r["weighted_f1"]
    } for r in rows])
    summary.to_csv(exp_dir / "seed_summary.csv", index=False)

    with open(exp_dir / "data_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wsn", required=True, help="Path to WSN-DS.csv")
    parser.add_argument("--uav", required=True, help="Path to UAVIDS-2025.csv")
    parser.add_argument("--out", default="results_stage2_classical")
    parser.add_argument("--seeds", default=SEEDS_DEFAULT)
    parser.add_argument(
        "--uav-ports", choices=["full", "both"], default="both",
        help="'full' runs UAV with ports; 'both' also runs without ports"
    )
    args = parser.parse_args()
    seeds = [int(v.strip()) for v in args.seeds.split(",") if v.strip()]
    if not seeds:
        raise ValueError("At least one seed is required.")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summaries = []

    Xw, yw, aw = load_wsn(args.wsn)
    summaries.append(run_experiment(
        "WSN-DS", "full_features", Xw, yw, aw, out, seeds
    ))

    Xu, yu, au = load_uav(args.uav, remove_ports=False)
    summaries.append(run_experiment(
        "UAVIDS-2025", "full_features", Xu, yu, au, out, seeds
    ))

    if args.uav_ports == "both":
        Xu_np, yu_np, au_np = load_uav(args.uav, remove_ports=True)
        summaries.append(run_experiment(
            "UAVIDS-2025", "without_ports", Xu_np, yu_np, au_np, out, seeds
        ))

    combined = pd.concat(summaries, ignore_index=True)
    combined.to_csv(out / "all_seed_summaries.csv", index=False)
    aggregate = combined.groupby(
        ["dataset", "variant", "model"]
    ).agg(
        accuracy_mean=("accuracy", "mean"),
        accuracy_std=("accuracy", "std"),
        macro_f1_mean=("macro_f1", "mean"),
        macro_f1_std=("macro_f1", "std"),
        weighted_f1_mean=("weighted_f1", "mean"),
        weighted_f1_std=("weighted_f1", "std")
    ).reset_index()
    aggregate.to_csv(out / "aggregate_summary.csv", index=False)

    print("\nClassical baselines completed.")
    print(f"Results folder: {out.resolve()}")
    print(f"Aggregate summary: {(out / 'aggregate_summary.csv').resolve()}")


if __name__ == "__main__":
    main()
