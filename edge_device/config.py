# config.py
import os

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.environ.get("IDS_DATA_DIR", os.path.join(PROJECT_DIR, "data"))
RESULTS_DIR = os.environ.get("IDS_RESULTS_DIR", os.path.join(PROJECT_DIR, "results"))

DATASETS = {
    "WSN-DS": {
        "path": os.path.join(DATA_DIR, "WSN-DS.csv"),
        "target_col": "Attack type",
        "drop_cols": ["id"],
    },
    "UAVIDS-2025": {
        "path": os.path.join(DATA_DIR, "UAVIDS-2025.csv"),
        "target_col": "label",
        "drop_cols": [],
    },
}

MODELS = [
    "Random Forest",
    "XGBoost",
    "Decision Tree",
    "Transformer",
    "CNN1D",
    "MLP",
    "Linear SVM",
    "Logistic Regression",
]

# Experiment settings (match the manuscript)
N_SAMPLES = 10_000         # 10,000 samples per run (matches Table 14)
WARMUP_SAMPLES = 50        # warmup samples (not counted)
BATCH_SIZE = 1             # single-record inference
REPETITIONS = 5            # 5 independent repetitions (matches Section 3.4)

# Power sampling
POWER_SAMPLE_INTERVAL = 0.2   # 5 Hz