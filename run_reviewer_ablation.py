#!/usr/bin/env python
"""
Reviewer 3 / Section 4.2 ablation experiments for Manuscript 645.

This script DOES NOT modify the original experiment scripts or overwrite
existing full_features / without_ports results.

Experiments run:
1) WSN-DS without the Time predictor:
   - Random Forest, XGBoost
   - Decision Tree, Linear SVM, Logistic Regression
   - MLP, CNN1D, Transformer
   - Seeds: 17, 29, 43, 71, 101

2) UAVIDS-2025 without SrcPort and DstPort:
   - MLP, CNN1D, Transformer only.
   - The five classical models' without_ports results already exist in
     results_stage2 and results_stage2_classical and are NOT rerun here.

All new outputs are placed in:
    results_reviewer_ablation/

Cleaning and preprocessing are delegated to the original project functions.
"""

from pathlib import Path
import json
import sys
import traceback

import pandas as pd

ROOT = Path(__file__).resolve().parent
WSN_FILE = ROOT / "WSN-DS.csv"
UAV_FILE = ROOT / "UAVIDS-2025.csv"
OUT_ROOT = ROOT / "results_reviewer_ablation"
SEEDS = [17, 29, 43, 71, 101]

DEEP_MODELS = ["MLP", "CNN1D", "Transformer"]


def require_files():
    missing = [str(p) for p in (WSN_FILE, UAV_FILE) if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Required dataset file(s) not found:\n" + "\n".join(missing)
        )


def remove_predictor(X, column, dataset_name):
    if column not in X.columns:
        raise KeyError(
            f"{dataset_name}: expected predictor '{column}' is absent. "
            f"Available predictors: {X.columns.tolist()}"
        )
    return X.drop(columns=[column]).copy()


def update_audit(audit, removed_columns, X):
    audit = dict(audit)
    previous = list(audit.get("excluded_columns", []))
    for col in removed_columns:
        if col not in previous:
            previous.append(col)
    audit["excluded_columns"] = previous
    audit["predictor_columns"] = X.columns.tolist()
    audit["ablation_removed_predictors"] = list(removed_columns)
    return audit


def as_frame(result, dataset, variant, source):
    if isinstance(result, pd.DataFrame):
        frame = result.copy()
    elif isinstance(result, list):
        frame = pd.DataFrame(result)
    elif isinstance(result, dict):
        frame = pd.DataFrame([result])
    else:
        raise TypeError(
            f"Unexpected summary type from {source}: {type(result).__name__}"
        )

    if not frame.empty:
        if "dataset" not in frame.columns:
            frame["dataset"] = dataset
        if "variant" not in frame.columns:
            frame["variant"] = variant
        frame["ablation_source"] = source
    return frame


def run_classical_wsn_time_ablation():
    import run_stage2 as stage2
    import run_stage2_classical as classical

    summaries = []

    print("\n[1/3] Random Forest and XGBoost — WSN-DS without Time")
    X, y, audit = stage2.load_wsn(str(WSN_FILE))
    X = remove_predictor(X, "Time", "WSN-DS")
    audit = update_audit(audit, ["Time"], X)
    out = OUT_ROOT / "stage2_rf_xgboost"
    out.mkdir(parents=True, exist_ok=True)

    result = stage2.run_experiment(
        "WSN-DS", "without_time", X, y, audit, out, SEEDS
    )
    summaries.append(
        as_frame(result, "WSN-DS", "without_time", "RF_XGBoost")
    )

    print("\n[2/3] Decision Tree, Linear SVM, Logistic Regression — WSN-DS without Time")
    Xc, yc, auditc = classical.load_wsn(str(WSN_FILE))
    Xc = remove_predictor(Xc, "Time", "WSN-DS")
    auditc = update_audit(auditc, ["Time"], Xc)
    outc = OUT_ROOT / "stage2_classical"
    outc.mkdir(parents=True, exist_ok=True)

    resultc = classical.run_experiment(
        "WSN-DS", "without_time", Xc, yc, auditc, outc, SEEDS
    )
    summaries.append(
        as_frame(resultc, "WSN-DS", "without_time", "Classical_Models")
    )

    return summaries


def run_deep_ablation():
    import torch
    import run_stage3_deep as deep

    summaries = []
    out = OUT_ROOT / "stage3_deep"
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\n[3/3] Deep models — device: {device}")
    print("Deep models:", ", ".join(DEEP_MODELS))

    # WSN-DS: remove Time only after applying the original WSN-DS cleaning,
    # including exact-duplicate and conflicting-feature/label handling.
    Xw, yw, auditw = deep.load_dataset(str(WSN_FILE), "WSN-DS")
    Xw = remove_predictor(Xw, "Time", "WSN-DS")
    auditw = update_audit(auditw, ["Time"], Xw)

    # UAVIDS-2025: the original loader removes identifiers/protocol as before;
    # this ablation additionally removes SrcPort and DstPort.
    Xu, yu, auditu = deep.load_dataset(str(UAV_FILE), "UAVIDS-2025")
    Xu = remove_predictor(Xu, "SrcPort", "UAVIDS-2025")
    Xu = remove_predictor(Xu, "DstPort", "UAVIDS-2025")
    auditu = update_audit(auditu, ["SrcPort", "DstPort"], Xu)

    deep_rows = []

    for dataset_name, variant, X, y, audit in [
        ("WSN-DS", "without_time", Xw, yw, auditw),
        ("UAVIDS-2025", "without_ports", Xu, yu, auditu),
    ]:
        for model_name in DEEP_MODELS:
            for seed in SEEDS:
                print(
                    f"\nTraining {dataset_name}/{variant}/{model_name}/seed={seed}"
                )
                row = deep.train_one(
                    model_name=model_name,
                    dataset_name=dataset_name,
                    variant=variant,
                    X=X,
                    y=y,
                    audit=audit,
                    seed=seed,
                    out_dir=out,
                    epochs=deep.EPOCHS_DEFAULT,
                    batch_size=deep.BATCH_DEFAULT,
                    patience=deep.PATIENCE_DEFAULT,
                    device=device,
                )
                deep_rows.append(row)
                pd.DataFrame(deep_rows).to_csv(
                    out / "all_seed_summaries_partial.csv",
                    index=False,
                    encoding="utf-8-sig",
                )

    deep_df = pd.DataFrame(deep_rows)
    deep_df.to_csv(
        out / "all_seed_summaries.csv", index=False, encoding="utf-8-sig"
    )
    if not deep_df.empty:
        agg = deep_df.groupby(
            ["dataset", "variant", "model"], as_index=False
        ).agg(
            accuracy_mean=("accuracy", "mean"),
            accuracy_std=("accuracy", "std"),
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_std=("macro_f1", "std"),
            weighted_f1_mean=("weighted_f1", "mean"),
            training_seconds_mean=("training_seconds", "mean"),
        )
    else:
        agg = pd.DataFrame()
    agg.to_csv(
        out / "aggregate_summary.csv", index=False, encoding="utf-8-sig"
    )
    summaries.append(deep_df.assign(ablation_source="Deep_Models"))
    return summaries


def main():
    require_files()

    # Refuse to reuse an old folder so that no previous ablation outputs
    # can be silently overwritten.
    if OUT_ROOT.exists() and any(OUT_ROOT.iterdir()):
        raise FileExistsError(
            f"Output folder already exists and is not empty:\n{OUT_ROOT}\n"
            "Rename or move that folder before running this script again."
        )
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    print("Project folder:", ROOT)
    print("Output folder:", OUT_ROOT)
    print("Seeds:", SEEDS)
    print("\nExisting full_features and classical without_ports results will not be changed.")

    all_summaries = []
    all_summaries.extend(run_classical_wsn_time_ablation())
    all_summaries.extend(run_deep_ablation())

    nonempty = [df for df in all_summaries if isinstance(df, pd.DataFrame) and not df.empty]
    if nonempty:
        combined = pd.concat(nonempty, ignore_index=True, sort=False)
        combined.to_csv(
            OUT_ROOT / "new_ablation_all_seed_summaries.csv",
            index=False,
            encoding="utf-8-sig",
        )

    manifest = {
        "seeds": SEEDS,
        "WSN-DS_without_time_models": [
            "RandomForest", "XGBoost", "DecisionTree",
            "LinearSVM", "LogisticRegression", "MLP", "CNN1D", "Transformer"
        ],
        "UAVIDS-2025_without_ports_new_models": DEEP_MODELS,
        "UAVIDS-2025_without_ports_existing_classical_models": [
            "RandomForest", "XGBoost", "DecisionTree",
            "LinearSVM", "LogisticRegression"
        ],
        "note": (
            "Original full_features outputs were not modified. Existing classical "
            "without_ports outputs were not rerun. New experiments are stored under "
            "results_reviewer_ablation."
        ),
    }
    with open(OUT_ROOT / "ablation_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print("\nABLATION EXPERIMENTS COMPLETED.")
    print("New outputs:", OUT_ROOT)
    print("Summary:", OUT_ROOT / "new_ablation_all_seed_summaries.csv")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("\nERROR:", exc, file=sys.stderr)
        traceback.print_exc()
        sys.exit(1)
