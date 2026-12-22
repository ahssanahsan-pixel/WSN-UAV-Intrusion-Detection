#!/usr/bin/env python3
"""
Stage 3: Tabular deep-learning baselines (MLP, 1D-CNN, feature-token Transformer)
for WSN-DS and UAVIDS-2025.

Important methodological note:
- These are tabular classifiers, not temporal sequence models.
- The 1D-CNN sees a fixed, documented feature order; adjacent columns are not
  claimed to be adjacent time steps.
- The Transformer treats each input feature as a token. It does not model time.
- LSTM/GRU are intentionally not included because the supplied CSVs do not
  provide sufficient verified temporal event sequences.
"""
import argparse, json, random, time
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    classification_report, confusion_matrix, f1_score
)
from sklearn.utils.class_weight import compute_class_weight

SEEDS_DEFAULT = "17,29,43,71,101"
EPOCHS_DEFAULT = 30
BATCH_DEFAULT = 512
PATIENCE_DEFAULT = 6

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def load_dataset(path, dataset):
    df = pd.read_csv(path)
    df.columns = [str(c).strip() for c in df.columns]
    if dataset == "WSN-DS":
        target = "Attack type"
        if target not in df.columns:
            raise ValueError(f"Missing target {target}. Found: {df.columns.tolist()}")
        n0 = len(df)
        df = df.drop_duplicates().copy()
        dup_removed = n0 - len(df)
        excluded = [c for c in ["id", "who CH"] if c in df.columns]
        X = df.drop(columns=[target] + excluded)
        y = df[target].astype(str)
        # Exclude all rows in feature-identical groups with conflicting labels.
        tmp = X.copy()
        tmp["_target_"] = y.values
        nunique = tmp.groupby(list(X.columns), dropna=False)["_target_"].nunique()
        conflict_keys = nunique[nunique > 1].index
        conflict_rows = 0
        if len(conflict_keys):
            keys = pd.MultiIndex.from_frame(X[list(X.columns)])
            mask = keys.isin(conflict_keys)
            conflict_rows = int(mask.sum())
            X, y = X.loc[~mask].copy(), y.loc[~mask].copy()
        audit = {"dataset": dataset, "exact_duplicates_removed": int(dup_removed),
                 "conflicting_feature_label_rows_excluded": conflict_rows,
                 "excluded_columns": excluded}
    elif dataset == "UAVIDS-2025":
        target = "label"
        if target not in df.columns:
            raise ValueError(f"Missing target {target}. Found: {df.columns.tolist()}")
        n0 = len(df)
        df = df.drop_duplicates().copy()
        dup_removed = n0 - len(df)
        excluded = [c for c in ["FlowID", "SrcAddr", "DstAddr", "Protocol"] if c in df.columns]
        X = df.drop(columns=[target] + excluded)
        y = df[target].astype(str)
        audit = {"dataset": dataset, "exact_duplicates_removed": int(dup_removed),
                 "conflicting_feature_label_rows_excluded": 0,
                 "excluded_columns": excluded}
    else:
        raise ValueError(dataset)
    # Convert to numeric only; nonnumeric fields are reported and dropped if entirely nonnumeric.
    X = X.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    all_missing = X.columns[X.isna().all()].tolist()
    if all_missing:
        X = X.drop(columns=all_missing)
    audit["all_missing_columns_dropped"] = all_missing
    audit["predictor_columns"] = X.columns.tolist()
    return X, y, audit

def split_and_preprocess(X, y, seed):
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=0.15, random_state=seed, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=0.17647058823529413,
        random_state=seed, stratify=y_trainval)
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    A = imputer.fit_transform(X_train)
    B = imputer.transform(X_val)
    C = imputer.transform(X_test)
    A = scaler.fit_transform(A).astype(np.float32)
    B = scaler.transform(B).astype(np.float32)
    C = scaler.transform(C).astype(np.float32)
    return A, B, C, np.asarray(y_train), np.asarray(y_val), np.asarray(y_test), imputer, scaler

class ArrayDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)
    def __len__(self):
        return len(self.y)
    def __getitem__(self, i):
        return self.X[i], self.y[i]

class MLP(nn.Module):
    def __init__(self, n_features, n_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, 256), nn.ReLU(), nn.BatchNorm1d(256), nn.Dropout(0.30),
            nn.Linear(256, 128), nn.ReLU(), nn.BatchNorm1d(128), nn.Dropout(0.25),
            nn.Linear(128, n_classes)
        )
    def forward(self, x):
        return self.net(x)

class CNN1D(nn.Module):
    def __init__(self, n_features, n_classes):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=3, padding=1), nn.ReLU(),
            nn.AdaptiveMaxPool1d(1), nn.Flatten(),
            nn.Dropout(0.25), nn.Linear(64, n_classes)
        )
    def forward(self, x):
        return self.conv(x.unsqueeze(1))

class FeatureTransformer(nn.Module):
    """Each scalar feature becomes a token via a learned feature-specific projection."""
    def __init__(self, n_features, n_classes, d_model=64, n_heads=4, n_layers=2):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(n_features, d_model) * 0.02)
        self.bias = nn.Parameter(torch.zeros(n_features, d_model))
        self.feature_embedding = nn.Parameter(torch.randn(1, n_features, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=128,
            dropout=0.20, batch_first=True, activation="gelu", norm_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(nn.Linear(d_model, 64), nn.GELU(),
                                  nn.Dropout(0.20), nn.Linear(64, n_classes))
    def forward(self, x):
        # x: [batch, features] -> [batch, features, d_model]
        tokens = x.unsqueeze(-1) * self.weight.unsqueeze(0) + self.bias.unsqueeze(0)
        tokens = tokens + self.feature_embedding
        encoded = self.encoder(tokens)
        pooled = self.norm(encoded.mean(dim=1))
        return self.head(pooled)

def make_model(name, n_features, n_classes):
    if name == "MLP":
        return MLP(n_features, n_classes)
    if name == "CNN1D":
        return CNN1D(n_features, n_classes)
    if name == "Transformer":
        return FeatureTransformer(n_features, n_classes)
    raise ValueError(name)


class FocalLoss(nn.Module):
    """Class-weighted focal loss for multi-class classification."""
    def __init__(self, weight=None, gamma=2.0):
        super().__init__()
        self.register_buffer("weight", weight if weight is not None else None)
        self.gamma = gamma

    def forward(self, logits, targets):
        log_probs = torch.log_softmax(logits, dim=1)
        log_pt = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        pt = log_pt.exp()
        focal_factor = (1.0 - pt).clamp(min=0.0).pow(self.gamma)
        loss = -focal_factor * log_pt
        if self.weight is not None:
            loss = loss * self.weight[targets]
        return loss.mean()


def predict(model, loader, device):
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            logits = model(xb)
            ps.extend(torch.argmax(logits, dim=1).cpu().numpy())
            ys.extend(yb.numpy())
    return np.asarray(ys), np.asarray(ps)

def evaluate(y_true, y_pred, class_names):
    ids = list(range(len(class_names)))
    pma, rma, fma, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0)
    pwe, rwe, fwe, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(pma), "macro_recall": float(rma),
        "macro_f1": float(fma), "weighted_precision": float(pwe),
        "weighted_recall": float(rwe), "weighted_f1": float(fwe),
        "classification_report": classification_report(
            y_true, y_pred, labels=ids, target_names=class_names,
            output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=ids).tolist(),
        "class_names": class_names
    }

def train_one(model_name, dataset_name, variant, X, y, audit, seed, out_dir,
              epochs, batch_size, patience, device):
    seed_everything(seed)
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    A, B, C, ya, yb, yc, imputer, scaler = split_and_preprocess(X, y_enc, seed)
    train_ds, val_ds, test_ds = ArrayDataset(A, ya), ArrayDataset(B, yb), ArrayDataset(C, yc)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    classes = np.unique(ya)
    class_weights = compute_class_weight(class_weight="balanced", classes=classes, y=ya)
    weights = torch.tensor(class_weights, dtype=torch.float32, device=device)
    model = make_model(model_name, A.shape[1], len(le.classes_)).to(device)
    if variant == "balanced_ce":
        criterion = nn.CrossEntropyLoss(weight=weights)
    elif variant == "focal_loss":
        criterion = FocalLoss(weight=weights, gamma=2.0).to(device)
    else:
        raise ValueError(f"Unknown loss variant: {variant}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2
    )

    best_f1, best_epoch, stale = -1.0, 0, 0
    best_state = None
    history = []
    start = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss, seen = 0.0, 0
        for xb, ybatch in train_loader:
            xb, ybatch = xb.to(device), ybatch.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, ybatch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            running_loss += float(loss.item()) * len(ybatch)
            seen += len(ybatch)

        vy, vp = predict(model, val_loader, device)
        val_macro_f1 = float(f1_score(vy, vp, average="macro", zero_division=0))
        scheduler.step(val_macro_f1)
        epoch_row = {"epoch": epoch, "train_loss": running_loss / max(seen, 1),
                     "validation_macro_f1": val_macro_f1}
        history.append(epoch_row)
        if val_macro_f1 > best_f1:
            best_f1, best_epoch, stale = val_macro_f1, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        print(f"[{dataset_name}/{variant}/{model_name}/seed={seed}] "
              f"epoch {epoch}/{epochs} loss={epoch_row['train_loss']:.5f} "
              f"val_macro_f1={val_macro_f1:.5f}")
        if stale >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    ty, tp = predict(model, test_loader, device)
    result = evaluate(ty, tp, le.classes_.tolist())
    result.update({
        "dataset": dataset_name, "variant": variant, "model": model_name,
        "seed": seed, "best_epoch": best_epoch, "best_validation_macro_f1": best_f1,
        "epochs_completed": len(history), "train_rows": len(ya),
        "validation_rows": len(yb), "test_rows": len(yc),
        "features_used": X.columns.tolist(), "device": str(device),
        "training_seconds": round(time.time() - start, 2),
        "architecture_note": (
            "Tabular feature model; no temporal sequence interpretation. "
            "CNN1D uses fixed feature-column order; Transformer uses feature tokens."
        )
    })

    exp_dir = Path(out_dir) / dataset_name / variant / model_name
    exp_dir.mkdir(parents=True, exist_ok=True)
    prefix = exp_dir / f"seed_{seed}"
    torch.save({"state_dict": model.state_dict(), "model_name": model_name,
                "n_features": A.shape[1], "n_classes": len(le.classes_),
                "class_names": le.classes_.tolist(),
                "feature_names": X.columns.tolist(), "seed": seed}, str(prefix) + ".pt")
    joblib.dump({"imputer": imputer, "scaler": scaler, "label_encoder": le,
                 "feature_names": X.columns.tolist()}, str(prefix) + "_preprocess.joblib")
    with open(str(prefix) + "_metrics.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    pd.DataFrame(history).to_csv(str(prefix) + "_history.csv", index=False)
    with open(exp_dir / "data_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)
    return {
        "dataset": dataset_name, "variant": variant, "model": model_name,
        "seed": seed, "accuracy": result["accuracy"],
        "macro_precision": result["macro_precision"],
        "macro_recall": result["macro_recall"], "macro_f1": result["macro_f1"],
        "weighted_f1": result["weighted_f1"], "best_epoch": best_epoch,
        "training_seconds": result["training_seconds"]
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wsn", required=True)
    ap.add_argument("--uav", required=True)
    ap.add_argument("--out", default="results_stage3")
    ap.add_argument("--seeds", default=SEEDS_DEFAULT)
    ap.add_argument("--epochs", type=int, default=EPOCHS_DEFAULT)
    ap.add_argument("--batch-size", type=int, default=BATCH_DEFAULT)
    ap.add_argument("--patience", type=int, default=PATIENCE_DEFAULT)
    ap.add_argument("--models", default="Transformer")
    ap.add_argument("--losses", default="balanced_ce,focal_loss")
    ap.add_argument("--datasets", default="WSN-DS,UAVIDS-2025")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("PyTorch:", torch.__version__, "| Device:", device)
    seeds = [int(s) for s in args.seeds.split(",")]
    models = [m.strip() for m in args.models.split(",")]
    losses = [v.strip() for v in args.losses.split(",")]
    datasets = [d.strip() for d in args.datasets.split(",")]
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    rows = []

    for dataset_name in datasets:
        path = args.wsn if dataset_name == "WSN-DS" else args.uav
        X, y, audit = load_dataset(path, dataset_name)
        for model_name in models:
            for loss_name in losses:
                for seed in seeds:
                    rows.append(train_one(
                        model_name, dataset_name, loss_name, X, y, audit, seed,
                        out, args.epochs, args.batch_size, args.patience, device
                    ))
                    pd.DataFrame(rows).to_csv(out / "all_seed_summaries_partial.csv", index=False)

    summary = pd.DataFrame(rows)
    summary.to_csv(out / "all_seed_summaries.csv", index=False)
    aggregate = summary.groupby(["dataset", "variant", "model"]).agg(
        accuracy_mean=("accuracy", "mean"), accuracy_std=("accuracy", "std"),
        macro_f1_mean=("macro_f1", "mean"), macro_f1_std=("macro_f1", "std"),
        weighted_f1_mean=("weighted_f1", "mean"),
        training_seconds_mean=("training_seconds", "mean")
    ).reset_index()
    aggregate.to_csv(out / "aggregate_summary.csv", index=False)
    print("\nStage 3 completed.")
    print(out / "all_seed_summaries.csv")
    print(out / "aggregate_summary.csv")

if __name__ == "__main__":
    main()
