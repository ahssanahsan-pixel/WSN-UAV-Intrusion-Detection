# data_loader.py
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

from config import DATASETS


def load_dataset(name: str):
    """Load a dataset and return X, y, classes (encoded and scaled)."""
    cfg = DATASETS[name]
    df = pd.read_csv(cfg["path"])

    for col in cfg["drop_cols"]:
        if col in df.columns:
            df = df.drop(columns=[col])

    target = cfg["target_col"]
    if target not in df.columns:
        raise ValueError(
            f"Target column '{target}' not found. "
            f"Columns: {list(df.columns)}"
        )

    y = df[target].values
    X = df.drop(columns=[target]).select_dtypes(include=[np.number]).values

    le = LabelEncoder()
    y = le.fit_transform(y)

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    return X.astype(np.float32), y.astype(np.int64), le.classes_