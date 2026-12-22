# models.py 
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


def build_model(name: str, input_dim: int, n_classes: int):
    """Build a model ready for training/inference.

    Settings match Section 3.3 of the manuscript:
      - Random Forest: 300 trees, unlimited depth
      - XGBoost: 300 boosting rounds, max_depth=6, learning_rate=0.1
      - Decision Tree: default
      - MLP: (64, 32) hidden layers
      - Linear SVM: linear kernel
      - Logistic Regression: multinomial
      - CNN1D / Transformer: PyTorch
    """
    if name == "Random Forest":
        return RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            random_state=42,
            n_jobs=1,
        )
    if name == "XGBoost":
        return XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.1,
            random_state=42,
            n_jobs=1,
            eval_metric="mlogloss",
        )
    if name == "Decision Tree":
        return DecisionTreeClassifier(random_state=42)
    if name == "MLP":
        return MLPClassifier(
            hidden_layer_sizes=(64, 32),
            max_iter=200,
            random_state=42,
        )
    if name == "Linear SVM":
        return LinearSVC(random_state=42, max_iter=2000)
    if name == "Logistic Regression":
        return LogisticRegression(max_iter=1000, random_state=42)
    if name == "CNN1D":
        return CNN1D(input_dim, n_classes) if TORCH_AVAILABLE else None
    if name == "Transformer":
        return TransformerModel(input_dim, n_classes) if TORCH_AVAILABLE else None
    raise ValueError(f"Unknown model: {name}")


if TORCH_AVAILABLE:
    class CNN1D(nn.Module):
        def __init__(self, input_dim, n_classes):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv1d(1, 32, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.AdaptiveAvgPool1d(1),
                nn.Flatten(),
                nn.Linear(32, n_classes),
            )

        def forward(self, x):
            # x: (batch, features) -> (batch, 1, features)
            return self.net(x.unsqueeze(1))

    class TransformerModel(nn.Module):
        def __init__(self, input_dim, n_classes, d_model=64, nhead=4, num_layers=2):
            super().__init__()
            self.proj = nn.Linear(input_dim, d_model)
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=d_model, nhead=nhead, batch_first=True
            )
            self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
            self.head = nn.Linear(d_model, n_classes)

        def forward(self, x):
            # x: (batch, features) -> (batch, 1, features)
            x = self.proj(x).unsqueeze(1)   # (batch, 1, d_model)
            x = self.encoder(x)
            return self.head(x.squeeze(1))