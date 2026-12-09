"""PyTorch Multi-Layer Perceptron (MLP) model and evaluation utilities."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader


class DiabetesMLP(nn.Module):
    """Lightweight Multi-Layer Perceptron for tabular diabetes risk prediction."""

    def __init__(self, input_dim: int = 21, hidden_dims: Tuple[int, int] = (64, 32), dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dims[0]),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dims[1], 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def compute_pos_weight(y: np.ndarray, device: torch.device) -> torch.Tensor:
    """Compute positive class weight (num_neg / num_pos) for imbalanced BCEWithLogitsLoss."""
    pos = float(np.sum(y == 1.0))
    neg = float(np.sum(y == 0.0))
    weight = neg / max(pos, 1.0)
    return torch.tensor([weight], dtype=torch.float32, device=device)


@torch.no_grad()
def predict_proba(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return ground-truth labels and predicted positive-class probabilities."""
    model.eval()
    all_targets = []
    all_probs = []

    for x_batch, y_batch in dataloader:
        x_batch = x_batch.to(device)
        logits = model(x_batch)
        probs = torch.sigmoid(logits).cpu().numpy().ravel()
        all_probs.append(probs)
        all_targets.append(y_batch.numpy().ravel())

    return np.concatenate(all_targets), np.concatenate(all_probs)


def evaluate_model(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    threshold: float = 0.5,
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
    """Evaluate a binary classification model using standard clinical metrics."""
    y_true, y_prob = predict_proba(model, dataloader, device)
    y_pred = (y_prob >= threshold).astype(np.int32)
    y_true_int = y_true.astype(np.int32)

    metrics = {
        "accuracy": float(accuracy_score(y_true_int, y_pred)),
        "precision": float(precision_score(y_true_int, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true_int, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true_int, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true_int, y_prob)),
    }
    return metrics, y_true, y_prob
