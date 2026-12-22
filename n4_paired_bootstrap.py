#!/usr/bin/env python3
"""
N4 paired, stratified bootstrap analysis (vectorized fast version) for existing IDS experiments.
Does NOT train or fine-tune models. It reuses cached per-sample predictions when available; otherwise it loads saved models and evaluates
each model on the exact seed-specific 15% test split used by the experiments.

Expected folders beside this script:
  WSN-DS.csv
  UAVIDS-2025.csv
  results_stage2/                  (RF + XGBoost joblib artifacts)
  results_stage2_classical/       (LR + DT + LinearSVM joblib artifacts)
  results_stage3_full/            (MLP + CNN1D + Transformer checkpoints)

Run:
  python n4_paired_bootstrap.py --wsn WSN-DS.csv --uav UAVIDS-2025.csv

Outputs:
  N4_bootstrap/predictions/*.csv
  N4_bootstrap/model_performance_bootstrap.csv
  N4_bootstrap/pairwise_macro_f1_bootstrap.csv
  N4_bootstrap/run_audit.json

Existing prediction CSVs in N4_bootstrap/predictions are reused after alignment checks.
"""
import argparse, json, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import torch
from torch import nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

SEEDS = [17, 29, 43, 71, 101]
MODELS = ["RandomForest", "XGBoost", "LogisticRegression",
          "DecisionTree", "LinearSVM", "MLP", "CNN1D", "Transformer"]

def load_dataset(path, ds):
    df = pd.read_csv(path)
    df.columns = [str(c).strip() for c in df.columns]
    if ds == "WSN-DS":
        target = "Attack type"
        if target not in df.columns:
            raise ValueError(f"{target} not found in {path}")
        df = df.drop_duplicates().copy()
        drop = [c for c in ["id", "who CH"] if c in df.columns]
        X = df.drop(columns=[target] + drop)
        y = df[target].astype(str)
        tmp = X.copy()
        tmp["_target_"] = y.values
        nunique = tmp.groupby(list(X.columns), dropna=False)["_target_"].nunique()
        ambiguous = nunique[nunique > 1].index
        if len(ambiguous):
            keys = pd.MultiIndex.from_frame(X[list(X.columns)])
            mask = keys.isin(ambiguous)
            X, y = X.loc[~mask].copy(), y.loc[~mask].copy()
    else:
        target = "label"
        if target not in df.columns:
            raise ValueError(f"{target} not found in {path}")
        df = df.drop_duplicates().copy()
        drop = [c for c in ["FlowID", "SrcAddr", "DstAddr", "Protocol"] if c in df.columns]
        X = df.drop(columns=[target] + drop)
        y = df[target].astype(str)

    X = X.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    X = X.drop(columns=X.columns[X.isna().all()])
    return X.reset_index(drop=True), y.reset_index(drop=True)

def split_test(X, y, seed):
    _, Xte, _, yte = train_test_split(
        X, y, test_size=0.15, random_state=seed, stratify=y
    )
    return Xte, np.asarray(yte)

class MLP(nn.Module):
    def __init__(self, nf, nc):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(nf,256), nn.ReLU(), nn.BatchNorm1d(256),
            nn.Dropout(.30), nn.Linear(256,128), nn.ReLU(), nn.BatchNorm1d(128),
            nn.Dropout(.25), nn.Linear(128,nc))
    def forward(self,x): return self.net(x)

class CNN1D(nn.Module):
    def __init__(self,nf,nc):
        super().__init__()
        self.conv=nn.Sequential(nn.Conv1d(1,32,3,padding=1),nn.ReLU(),
            nn.Conv1d(32,64,3,padding=1),nn.ReLU(),nn.AdaptiveMaxPool1d(1),
            nn.Flatten(),nn.Dropout(.25),nn.Linear(64,nc))
    def forward(self,x): return self.conv(x.unsqueeze(1))

class FeatureTransformer(nn.Module):
    def __init__(self,nf,nc,d=64,heads=4,layers=2):
        super().__init__()
        self.weight=nn.Parameter(torch.randn(nf,d)*.02)
        self.bias=nn.Parameter(torch.zeros(nf,d))
        self.feature_embedding=nn.Parameter(torch.randn(1,nf,d)*.02)
        layer=nn.TransformerEncoderLayer(d_model=d,nhead=heads,dim_feedforward=128,
            dropout=.20,batch_first=True,activation="gelu",norm_first=True)
        self.encoder=nn.TransformerEncoder(layer,num_layers=layers)
        self.norm=nn.LayerNorm(d)
        self.head=nn.Sequential(nn.Linear(d,64),nn.GELU(),nn.Dropout(.20),nn.Linear(64,nc))
    def forward(self,x):
        z=x.unsqueeze(-1)*self.weight.unsqueeze(0)+self.bias.unsqueeze(0)+self.feature_embedding
        return self.head(self.norm(self.encoder(z).mean(dim=1)))

def predict_classical(model_name, ds, seed, Xte, yte, stage2, classical):
    if model_name in ("RandomForest", "XGBoost"):
        p = stage2 / ds / "full_features" / f"{model_name}_seed_{seed}.joblib"
    else:
        p = classical / ds / "full_features" / f"{model_name}_seed_{seed}.joblib"
    if not p.exists():
        raise FileNotFoundError(f"Missing saved artifact: {p}")
    obj = joblib.load(p)
    cols = obj.get("feature_columns")
    if cols is None:
        raise KeyError(f"feature_columns missing in {p}")
    xx = Xte[cols].apply(pd.to_numeric, errors="coerce").replace([np.inf,-np.inf],np.nan)
    xx = obj["imputer"].transform(xx)
    scaler = obj.get("scaler")
    if scaler is not None:
        xx = scaler.transform(xx)
    pred = obj["model"].predict(xx)
    le = obj["label_encoder"]
    return np.asarray(yte, dtype=str), le.inverse_transform(np.asarray(pred, dtype=int)).astype(str)

def predict_deep(ds, model_name, seed, Xte, yte, stage3):
    folder = stage3 / ds / "full_features" / model_name
    prefix = folder / f"seed_{seed}"
    cp = Path(str(prefix) + ".pt")
    pp = Path(str(prefix) + "_preprocess.joblib")
    if not cp.exists() or not pp.exists():
        raise FileNotFoundError(f"Missing deep model/preprocessor: {prefix}")
    prep = joblib.load(pp)
    cols = prep["feature_names"]
    xx = Xte[cols].apply(pd.to_numeric, errors="coerce").replace([np.inf,-np.inf],np.nan)
    xx = prep["scaler"].transform(prep["imputer"].transform(xx)).astype(np.float32)
    try:
        ck = torch.load(cp, map_location="cpu", weights_only=False)
    except TypeError:
        ck = torch.load(cp, map_location="cpu")
    cls = {"MLP": MLP, "CNN1D": CNN1D, "Transformer": FeatureTransformer}[model_name]
    net = cls(ck["n_features"], ck["n_classes"])
    net.load_state_dict(ck["state_dict"])
    net.eval()
    with torch.no_grad():
        logits = net(torch.tensor(xx, dtype=torch.float32))
        pred_ids = torch.argmax(logits, dim=1).numpy()
    le = prep["label_encoder"]
    return np.asarray(yte, dtype=str), le.inverse_transform(pred_ids).astype(str)

def stratified_bootstrap_indices(y, rng):
    """Resample within each true class, preserving each class's observed count."""
    y = np.asarray(y)
    pieces = []
    for cls in np.unique(y):
        idx = np.flatnonzero(y == cls)
        pieces.append(rng.choice(idx, size=len(idx), replace=True))
    return np.concatenate(pieces)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wsn", required=True)
    ap.add_argument("--uav", required=True)
    ap.add_argument("--stage2", default="results_stage2")
    ap.add_argument("--classical", default="results_stage2_classical")
    ap.add_argument("--stage3", default="results_stage3_full")
    ap.add_argument("--out", default="N4_bootstrap")
    ap.add_argument("--n-bootstrap", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=20261206)
    a = ap.parse_args()

    stage2, classical, stage3, out = map(Path, [a.stage2,a.classical,a.stage3,a.out])
    pred_dir = out / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    datasets = {"WSN-DS": a.wsn, "UAVIDS-2025": a.uav}
    audit = {"bootstrap_replicates": a.n_bootstrap, "confidence_level": 0.95,
             "resampling": "stratified paired bootstrap within each seed-specific test set",
             "seeds": SEEDS, "datasets": {}, "models": MODELS}
    all_predictions = {}

    for ds, path in datasets.items():
        X, y = load_dataset(path, ds)
        le = LabelEncoder()
        yy = le.fit_transform(y)
        class_names = le.classes_.astype(str)
        audit["datasets"][ds] = {"retained_rows": int(len(X)),
                                  "classes": class_names.tolist(),
                                  "per_seed_test_rows": {}}
        for seed in SEEDS:
            Xte, yte_ids = split_test(X, yy, seed)
            yte = class_names[yte_ids]
            audit["datasets"][ds]["per_seed_test_rows"][str(seed)] = int(len(yte))
            for model in MODELS:
                cache_file = pred_dir / f"{ds}_{model}_seed{seed}_predictions.csv"
                if cache_file.exists():
                    cached = pd.read_csv(cache_file)
                    yt = cached["y_true"].astype(str).to_numpy()
                    yp = cached["y_pred"].astype(str).to_numpy()
                    if len(yt) != len(yte) or not np.array_equal(yt, yte):
                        raise RuntimeError(
                            f"Cached prediction alignment mismatch: {cache_file}. "
                            "Do not reuse this cache; remove the N4_bootstrap/predictions folder."
                        )
                else:
                    if model in ("MLP","CNN1D","Transformer"):
                        yt, yp = predict_deep(ds, model, seed, Xte, yte, stage3)
                    else:
                        yt, yp = predict_classical(model, ds, seed, Xte, yte, stage2, classical)
                    if not np.array_equal(yt, yte):
                        raise RuntimeError(f"Label alignment error: {ds}/{model}/seed={seed}")
                    pd.DataFrame({"y_true":yt,"y_pred":yp}).to_csv(cache_file, index=False)
                all_predictions[(ds,seed,model)] = (yt,yp)
        print(f"[OK] {ds}: loaded predictions for {len(MODELS)} models x {len(SEEDS)} seeds")

    # Fast paired stratified bootstrap. The same sampled row indices are used
    # for every model in each replicate, preserving the paired design.
    rng = np.random.default_rng(a.seed)
    performance_rows, pair_rows = [], []
    B = a.n_bootstrap
    class_pairs = [(i, j) for i in range(len(MODELS)) for j in range(i + 1, len(MODELS))]

    for ds in datasets:
        # Bootstrap distributions are averaged over the five seed-specific splits.
        metric_boot_sum = np.zeros((B, len(MODELS), 3), dtype=np.float64)
        pair_boot_sum = np.zeros((B, len(class_pairs)), dtype=np.float64)
        observed_metric_sum = np.zeros((len(MODELS), 3), dtype=np.float64)
        observed_pair_sum = np.zeros(len(class_pairs), dtype=np.float64)
        n_classes = len(audit["datasets"][ds]["classes"])
        class_names = np.asarray(audit["datasets"][ds]["classes"], dtype=str)
        chunk_size = 100

        for seed in SEEDS:
            yt = all_predictions[(ds, seed, MODELS[0])][0]
            y_ids = pd.Categorical(yt, categories=class_names).codes
            if np.any(y_ids < 0):
                raise RuntimeError(f"Unknown true label in {ds}, seed={seed}")
            pred_ids = []
            for model in MODELS:
                yp = all_predictions[(ds, seed, model)][1]
                p_ids = pd.Categorical(yp, categories=class_names).codes
                if np.any(p_ids < 0):
                    raise RuntimeError(f"Unknown predicted label in {ds}/{model}, seed={seed}")
                pred_ids.append(p_ids)
            pred_ids = np.asarray(pred_ids, dtype=np.int32)  # models x samples
            class_indices = [np.flatnonzero(y_ids == c) for c in range(n_classes)]
            supports = np.asarray([len(ix) for ix in class_indices], dtype=np.float64)
            n_total = float(len(y_ids))

            # Observed confusion matrices and metrics.
            obs_cm = np.zeros((len(MODELS), n_classes, n_classes), dtype=np.int64)
            for mi in range(len(MODELS)):
                obs_cm[mi] = np.bincount(
                    y_ids * n_classes + pred_ids[mi],
                    minlength=n_classes * n_classes
                ).reshape(n_classes, n_classes)
            tp = np.diagonal(obs_cm, axis1=1, axis2=2).astype(float)
            fp = obs_cm.sum(axis=1).astype(float) - tp
            fn = obs_cm.sum(axis=2).astype(float) - tp
            denom = 2 * tp + fp + fn
            f1c = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
            obs_macro = f1c.mean(axis=1)
            obs_acc = tp.sum(axis=1) / n_total
            obs_weighted = (f1c * supports[None, :]).sum(axis=1) / n_total
            observed_metric_sum += np.column_stack([obs_macro, obs_acc, obs_weighted])
            observed_pair_sum += np.asarray([obs_macro[i] - obs_macro[j] for i, j in class_pairs])

            # Process replicates in chunks to bound memory. For each true class,
            # sample row indices once and reuse them across all models (paired).
            for lo in range(0, B, chunk_size):
                hi = min(B, lo + chunk_size)
                nb = hi - lo
                cms = np.zeros((nb, len(MODELS), n_classes, n_classes), dtype=np.int32)
                for true_c, ix in enumerate(class_indices):
                    sampled = rng.choice(ix, size=(nb, len(ix)), replace=True)
                    row_offsets = (np.arange(nb, dtype=np.int64) * n_classes)[:, None]
                    for mi in range(len(MODELS)):
                        sampled_pred = pred_ids[mi][sampled]
                        codes = (row_offsets + sampled_pred).ravel()
                        cms[:, mi, true_c, :] = np.bincount(
                            codes, minlength=nb * n_classes
                        ).reshape(nb, n_classes)

                tp_b = np.diagonal(cms, axis1=2, axis2=3).astype(np.float64)
                fp_b = cms.sum(axis=2).astype(np.float64) - tp_b
                fn_b = cms.sum(axis=3).astype(np.float64) - tp_b
                den_b = 2 * tp_b + fp_b + fn_b
                f1_b = np.divide(2 * tp_b, den_b, out=np.zeros_like(tp_b), where=den_b > 0)
                macro_b = f1_b.mean(axis=2)
                acc_b = tp_b.sum(axis=2) / n_total
                weighted_b = (f1_b * supports[None, None, :]).sum(axis=2) / n_total
                metric_boot_sum[lo:hi, :, 0] += macro_b
                metric_boot_sum[lo:hi, :, 1] += acc_b
                metric_boot_sum[lo:hi, :, 2] += weighted_b
                for pi, (mi, mj) in enumerate(class_pairs):
                    pair_boot_sum[lo:hi, pi] += macro_b[:, mi] - macro_b[:, mj]

        metric_boot = metric_boot_sum / len(SEEDS)
        pair_boot = pair_boot_sum / len(SEEDS)
        observed_metrics = observed_metric_sum / len(SEEDS)
        observed_pairs = observed_pair_sum / len(SEEDS)
        metric_names = ["macro_f1", "accuracy", "weighted_f1"]
        for mi, model in enumerate(MODELS):
            for ki, metric in enumerate(metric_names):
                lo, hi = np.percentile(metric_boot[:, mi, ki], [2.5, 97.5])
                performance_rows.append({
                    "dataset": ds, "model": model, "metric": metric,
                    "mean_across_seeds": float(observed_metrics[mi, ki]),
                    "bootstrap_95CI_lower": float(lo),
                    "bootstrap_95CI_upper": float(hi),
                    "n_seeds": len(SEEDS), "bootstrap_replicates": B
                })
        for pi, (mi, mj) in enumerate(class_pairs):
            lo, hi = np.percentile(pair_boot[:, pi], [2.5, 97.5])
            # The percentile CI is the primary inferential output. The
            # sign-based p-value is retained as exploratory only.
            p_raw = min(1.0, 2.0 * min(np.mean(pair_boot[:, pi] <= 0),
                                      np.mean(pair_boot[:, pi] >= 0)))
            pair_rows.append({
                "dataset": ds, "model_1": MODELS[mi], "model_2": MODELS[mj],
                "mean_macro_f1_difference": float(observed_pairs[pi]),
                "bootstrap_95CI_lower": float(lo),
                "bootstrap_95CI_upper": float(hi),
                "bootstrap_p_raw_exploratory": float(p_raw),
                "bootstrap_replicates": B, "n_seeds": len(SEEDS)
            })
        print(f"[OK] {ds}: completed {B} paired bootstrap replicates across {len(SEEDS)} seeds")

    perf = pd.DataFrame(performance_rows)
    pairs = pd.DataFrame(pair_rows)
    # Keep the exploratory p-value separate; the CI is the primary inference.
    pairs["bootstrap_p_holm_exploratory"] = np.nan
    for ds, idx in pairs.groupby("dataset").groups.items():
        vals = pairs.loc[idx, "bootstrap_p_raw_exploratory"].to_numpy()
        order = np.argsort(vals)
        adjusted = np.empty(len(vals))
        running = 0.0
        for rank, pos in enumerate(order):
            value = min(1.0, (len(vals) - rank) * vals[pos])
            running = max(running, value)
            adjusted[pos] = running
        pairs.loc[idx, "bootstrap_p_holm_exploratory"] = adjusted

    perf.to_csv(out / "model_performance_bootstrap.csv", index=False)
    pairs.to_csv(out / "pairwise_macro_f1_bootstrap.csv", index=False)
    with open(out / "run_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)
    print("\nN4 paired bootstrap completed.")
    print("Outputs:", out.resolve())
    print("Primary interpretation: a 95% paired-bootstrap CI excluding zero indicates a pairwise Macro-F1 difference.")
    print("P-values are exploratory sign-based estimates, not a replacement for the confidence intervals.")
    print("This is a paired bootstrap over the five seed-specific held-out test sets; it is not repeated CV.")

if __name__ == "__main__":
    main()
