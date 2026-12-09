"""Plotting utilities for Federated Learning convergence and paradigm comparison."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]


def plot_fl_convergence(history: List[Dict[str, float]], out_path: str | Path) -> None:
    """Plot global Federated Learning metrics across communication rounds."""
    rounds = [h["round"] for h in history]
    acc = [h["accuracy"] for h in history]
    rec = [h["recall"] for h in history]
    f1 = [h["f1"] for h in history]
    auc = [h["roc_auc"] for h in history]

    fig, ax = plt.subplots(figsize=(8.0, 4.8), dpi=200)
    ax.plot(rounds, auc, marker="o", markersize=4, linewidth=1.8, label="ROC-AUC")
    ax.plot(rounds, rec, marker="s", markersize=4, linewidth=1.8, label="Recall (Sensitivity)")
    ax.plot(rounds, acc, marker="^", markersize=4, linewidth=1.8, label="Accuracy")
    ax.plot(rounds, f1, marker="d", markersize=4, linewidth=1.8, label="F1-Score")

    ax.set_title("Federated Learning (FedAvg) Convergence Across Communication Rounds", fontsize=12, fontweight="bold")
    ax.set_xlabel("Communication Round", fontsize=11)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_ylim(0.0, 1.0)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", frameon=True)

    plt.tight_layout()
    plt.savefig(out_path, dpi=200, facecolor="white")
    plt.close(fig)


def plot_paradigm_comparison(
    centralized_metrics: Dict[str, float],
    fl_metrics: Dict[str, float],
    local_avg_metrics: Dict[str, float],
    out_path: str | Path,
) -> None:
    """Plot grouped bar chart comparing Centralized, Federated (FedAvg), and Local Learning."""
    metric_keys = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]

    x = np.arange(len(metric_keys))
    width = 0.25

    cent_vals = [centralized_metrics[k] for k in metric_keys]
    fl_vals = [fl_metrics[k] for k in metric_keys]
    loc_vals = [local_avg_metrics[k] for k in metric_keys]

    fig, ax = plt.subplots(figsize=(8.8, 5.0), dpi=200)
    b1 = ax.bar(x - width, cent_vals, width, label="Centralized Learning")
    b2 = ax.bar(x, fl_vals, width, label="Federated Learning (FedAvg)")
    b3 = ax.bar(x + width, loc_vals, width, label="Local Learning (5-Hospital Avg)")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.2,
            )

    ax.set_title("Comparison of Centralized, Federated (FedAvg), and Local Learning", fontsize=12, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=10.5)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_ylim(0.0, 1.05)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper right", frameon=True)

    plt.tight_layout()
    plt.savefig(out_path, dpi=200, facecolor="white")
    plt.close(fig)


def plot_roc_curves(
    y_true: np.ndarray,
    centralized_probs: np.ndarray,
    fl_probs: np.ndarray,
    local_probs_dict: Dict[str, np.ndarray],
    out_path: str | Path,
) -> None:
    """Plot ROC curves comparing Centralized, Federated (FedAvg), and Local hospital models."""
    fig, ax = plt.subplots(figsize=(7.5, 5.5), dpi=200)

    fpr_c, tpr_c, _ = roc_curve(y_true, centralized_probs)
    fpr_f, tpr_f, _ = roc_curve(y_true, fl_probs)

    ax.plot(fpr_c, tpr_c, linewidth=2.2, label="Centralized Learning")
    ax.plot(fpr_f, tpr_f, linewidth=2.2, linestyle="--", label="Federated Learning (FedAvg)")

    for name, probs in local_probs_dict.items():
        fpr_l, tpr_l, _ = roc_curve(y_true, probs)
        ax.plot(fpr_l, tpr_l, linewidth=1.0, alpha=0.65, linestyle=":", label=f"Local: {name}")

    ax.plot([0, 1], [0, 1], color="gray", linestyle="-.", linewidth=0.9, label="Random Baseline")
    ax.set_title("ROC Curves: Centralized vs. Federated vs. Local Models", fontsize=12, fontweight="bold")
    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate (Recall)", fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", fontsize=8.5, frameon=True)

    plt.tight_layout()
    plt.savefig(out_path, dpi=200, facecolor="white")
    plt.close(fig)
