"""Generate and save ROC/PR curves and confusion matrix plots."""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    auc,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)

from config import RESULTS_DIR

CURVES_DIR = os.path.join(RESULTS_DIR, "curves")
CONFUSION_DIR = os.path.join(RESULTS_DIR, "confusion_matrices")
MODELS_DIR = os.path.join(RESULTS_DIR, "models")


def _artifact_name(time_moment: str, complication: str, suffix: str) -> str:
    return f"{time_moment}_{complication}_{suffix}"


def plot_roc_curves(
    y_true: np.ndarray,
    y_proba_by_model: dict[str, np.ndarray],
    time_moment: str,
    complication: str,
) -> str:
    """Plot ROC curves for all models and save to results/curves/."""
    os.makedirs(CURVES_DIR, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 6))

    for model_name, y_proba in y_proba_by_model.items():
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, linewidth=2, label=f"{model_name} (AUC = {roc_auc:.3f})")

    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random classifier")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curves — {complication} ({time_moment.replace('_', ' ')})")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    path = os.path.join(CURVES_DIR, _artifact_name(time_moment, complication, "roc.png"))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_pr_curves(
    y_true: np.ndarray,
    y_proba_by_model: dict[str, np.ndarray],
    time_moment: str,
    complication: str,
) -> str:
    """Plot precision-recall curves for all models and save to results/curves/."""
    os.makedirs(CURVES_DIR, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 6))

    baseline = y_true.mean()
    for model_name, y_proba in y_proba_by_model.items():
        precision, recall, _ = precision_recall_curve(y_true, y_proba)
        pr_auc = auc(recall, precision)
        ax.plot(recall, precision, linewidth=2, label=f"{model_name} (AUC = {pr_auc:.3f})")

    ax.axhline(baseline, color="k", linestyle="--", linewidth=1, label=f"Baseline ({baseline:.3f})")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"Precision-Recall Curves — {complication} ({time_moment.replace('_', ' ')})")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    path = os.path.join(CURVES_DIR, _artifact_name(time_moment, complication, "pr.png"))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    time_moment: str,
    complication: str,
    model_name: str,
) -> str:
    """Plot and save confusion matrix for the best model."""
    os.makedirs(CONFUSION_DIR, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No complication", "Complication"],
        yticklabels=["No complication", "Complication"],
        ax=ax,
        cbar=False,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(
        f"Confusion Matrix — {complication}\n"
        f"{model_name} ({time_moment.replace('_', ' ')})"
    )
    fig.tight_layout()

    path = os.path.join(
        CONFUSION_DIR,
        _artifact_name(time_moment, complication, "confusion_matrix.png"),
    )
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
