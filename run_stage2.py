#!/usr/bin/env python3
"""
Stage 2: Random Forest vs XGBoost, plus UAV port-feature ablation.
Uses the same 70/15/15 stratified split and five seeds as Stage 1.
The test split is used once for final evaluation only.
"""
import argparse, json, random
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    classification_report, confusion_matrix
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

SEEDS = [17, 29, 43, 71, 101]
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
        "exact_duplicates_removed": int(before-len(df)),
        "ambiguous_feature_label_rows_excluded": 0,
        "excluded_columns": drop_cols,
        "predictor_columns": X.columns.tolist()
    }
    return X, y, audit

def split_data(X, y, seed):
    X_tv, X_test, y_tv, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=seed, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tv, y_tv, test_size=VAL_SIZE_FROM_REMAINDER,
        random_state=seed, stratify=y_tv)
    return X_train, X_val, X_test, y_train, y_val, y_test

def numeric_impute(X_train, X_val, X_test):
    def to_num(frame):
        return frame.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    tr, va, te = to_num(X_train), to_num(X_val), to_num(X_test)
    keep = tr.columns[tr.notna().any(axis=0)]
    tr, va, te = tr[keep], va[keep], te[keep]
    imp = SimpleImputer(strategy="median")
    A = imp.fit_transform(tr)
    B = imp.transform(va)
    C = imp.transform(te)
    return A, B, C, imp, keep.tolist()

def metric_dict(y_true, pred, class_ids, class_names):
    pma, rma, fma, _ = precision_recall_fscore_support(
        y_true, pred, average="macro", zero_division=0)
    pwe, rwe, fwe, _ = precision_recall_fscore_support(
        y_true, pred, average="weighted", zero_division=0)
    report = classification_report(
        y_true, pred, labels=class_ids, target_names=class_names,
        output_dict=True, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "macro_precision": float(pma), "macro_recall": float(rma),
        "macro_f1": float(fma), "weighted_precision": float(pwe),
        "weighted_recall": float(rwe), "weighted_f1": float(fwe),
        "classification_report": report,
        "confusion_matrix": confusion_matrix(y_true, pred, labels=class_ids).tolist(),
        "class_names": class_names
    }

def run_experiment(dataset, variant, X, y, audit, out_dir, seeds):
    exp_dir = Path(out_dir) / dataset / variant
    exp_dir.mkdir(parents=True, exist_ok=True)
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    ids = list(range(len(le.classes_)))
    names = le.classes_.tolist()
    rows = []

    for seed in seeds:
        set_seed(seed)
        Xtr, Xval, Xte, ytr, yval, yte = split_data(X, y_enc, seed)
        A, B, C, imputer, used_features = numeric_impute(Xtr, Xval, Xte)

        # RF baseline: balanced_subsample handles class imbalance in training.
        rf = RandomForestClassifier(
            n_estimators=300, max_features="sqrt", min_samples_leaf=1,
            class_weight="balanced_subsample", n_jobs=-1, random_state=seed
        )
        rf.fit(A, ytr)
        rf_pred = rf.predict(C)
        rf_result = metric_dict(yte, rf_pred, ids, names)
        rf_result.update({
            "dataset": dataset, "variant": variant, "model": "RandomForest",
            "seed": seed, "train_rows": len(ytr), "validation_rows": len(yval),
            "test_rows": len(yte), "features_used": used_features
        })
        with open(exp_dir / f"RandomForest_seed_{seed}.json", "w", encoding="utf-8") as f:
            json.dump(rf_result, f, ensure_ascii=False, indent=2)
        joblib.dump({"model": rf, "imputer": imputer, "label_encoder": le,
                     "feature_columns": used_features, "seed": seed},
                    exp_dir / f"RandomForest_seed_{seed}.joblib")
        rows.append(rf_result)

        # XGBoost: class-balanced sample weights; validation set used for early stopping.
        weights = compute_sample_weight(class_weight="balanced", y=ytr)
        xgb = XGBClassifier(
            objective="multi:softprob",
            num_class=len(le.classes_),
            eval_metric="mlogloss",
            n_estimators=800,
            learning_rate=0.05,
            max_depth=6,
            min_child_weight=2,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            tree_method="hist",
            n_jobs=-1,
            random_state=seed,
            early_stopping_rounds=30
        )
        xgb.fit(A, ytr, sample_weight=weights, eval_set=[(B, yval)], verbose=False)
        xgb_pred = xgb.predict(C).astype(int)
        xgb_result = metric_dict(yte, xgb_pred, ids, names)
        xgb_result.update({
            "dataset": dataset, "variant": variant, "model": "XGBoost",
            "seed": seed, "train_rows": len(ytr), "validation_rows": len(yval),
            "test_rows": len(yte), "best_iteration": int(xgb.best_iteration),
            "features_used": used_features
        })
        with open(exp_dir / f"XGBoost_seed_{seed}.json", "w", encoding="utf-8") as f:
            json.dump(xgb_result, f, ensure_ascii=False, indent=2)
        joblib.dump({"model": xgb, "imputer": imputer, "label_encoder": le,
                     "feature_columns": used_features, "seed": seed},
                    exp_dir / f"XGBoost_seed_{seed}.joblib")
        rows.append(xgb_result)

    summary = pd.DataFrame([{
        "dataset": r["dataset"], "variant": r["variant"], "model": r["model"],
        "seed": r["seed"], "accuracy": r["accuracy"],
        "macro_precision": r["macro_precision"], "macro_recall": r["macro_recall"],
        "macro_f1": r["macro_f1"], "weighted_f1": r["weighted_f1"],
        "best_iteration": r.get("best_iteration", "")
    } for r in rows])
    summary.to_csv(exp_dir / "seed_summary.csv", index=False)
    with open(exp_dir / "data_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)
    return summary

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wsn", required=True)
    ap.add_argument("--uav", required=True)
    ap.add_argument("--out", default="results_stage2")
    ap.add_argument("--seeds", default="17,29,43,71,101")
    args = ap.parse_args()
    seeds = [int(v) for v in args.seeds.split(",")]
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    summaries = []

    Xw, yw, aw = load_wsn(args.wsn)
    summaries.append(run_experiment("WSN-DS", "full_features", Xw, yw, aw, out, seeds))

    Xu, yu, au = load_uav(args.uav, remove_ports=False)
    summaries.append(run_experiment("UAVIDS-2025", "full_features", Xu, yu, au, out, seeds))

    Xu_np, yu_np, au_np = load_uav(args.uav, remove_ports=True)
    summaries.append(run_experiment("UAVIDS-2025", "without_ports", Xu_np, yu_np, au_np, out, seeds))

    combined = pd.concat(summaries, ignore_index=True)
    combined.to_csv(out / "all_seed_summaries.csv", index=False)
    aggregate = combined.groupby(["dataset", "variant", "model"]).agg(
        accuracy_mean=("accuracy", "mean"), accuracy_std=("accuracy", "std"),
        macro_f1_mean=("macro_f1", "mean"), macro_f1_std=("macro_f1", "std"),
        weighted_f1_mean=("weighted_f1", "mean")
    ).reset_index()
    aggregate.to_csv(out / "aggregate_summary.csv", index=False)
    print("Stage 2 completed. See:")
    print(out / "all_seed_summaries.csv")
    print(out / "aggregate_summary.csv")

if __name__ == "__main__":
    main()
