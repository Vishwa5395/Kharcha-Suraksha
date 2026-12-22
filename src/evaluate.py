"""Reusable classification evaluation metrics and visualisations for imbalanced fraud detection."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def compute_binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    model_name: str = "model",
) -> dict[str, Any]:
    """Compute comprehensive imbalanced classification metrics at a given threshold."""
    y_true = np.asarray(y_true, dtype=np.int8)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    y_pred = (y_prob >= threshold).astype(np.int8)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0

    try:
        roc_auc = float(roc_auc_score(y_true, y_prob))
    except ValueError:
        roc_auc = float("nan")

    try:
        pr_auc = float(average_precision_score(y_true, y_prob))
    except ValueError:
        pr_auc = float("nan")

    return {
        "model": model_name,
        "threshold": float(threshold),
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "f2": float(fbeta_score(y_true, y_pred, beta=2.0, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)) if len(np.unique(y_pred)) > 1 else 0.0,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "fpr": fpr,
        "fnr": fnr,
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


def plot_pr_curves(
    y_true: np.ndarray,
    model_probs: dict[str, np.ndarray],
    output_path: Path | str,
    title: str = "Precision-Recall Curves (Validation Partition)",
) -> None:
    plt.figure(figsize=(8.5, 6))
    baseline = float(np.mean(y_true))
    for name, probs in model_probs.items():
        prec, rec, _ = precision_recall_curve(y_true, probs)
        ap = average_precision_score(y_true, probs)
        plt.plot(rec, prec, lw=1.8, label=f"{name} (PR-AUC = {ap:.4f})")
    plt.axhline(baseline, color="gray", ls="--", lw=1.2, label=f"No-skill baseline ({baseline:.4f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(title)
    plt.xlim([0, 1])
    plt.ylim([0, 1.02])
    plt.legend(loc="upper right", fontsize=8.5)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_roc_curves(
    y_true: np.ndarray,
    model_probs: dict[str, np.ndarray],
    output_path: Path | str,
    title: str = "ROC Curves (Validation Partition)",
) -> None:
    plt.figure(figsize=(8.5, 6))
    for name, probs in model_probs.items():
        fpr, tpr, _ = roc_curve(y_true, probs)
        auc = roc_auc_score(y_true, probs)
        plt.plot(fpr, tpr, lw=1.8, label=f"{name} (ROC-AUC = {auc:.4f})")
    plt.plot([0, 1], [0, 1], color="gray", ls="--", lw=1.2, label="Random (0.5000)")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate (Recall)")
    plt.title(title)
    plt.xlim([0, 1])
    plt.ylim([0, 1.02])
    plt.legend(loc="lower right", fontsize=8.5)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_path: Path | str,
    title: str = "Confusion Matrix",
) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    plt.figure(figsize=(5.5, 4.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt=",d",
        cmap="Blues",
        xticklabels=["Pred Legit", "Pred Fraud"],
        yticklabels=["Actual Legit", "Actual Fraud"],
    )
    plt.title(title)
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_model_comparison(
    comparison_df: pd.DataFrame,
    output_path: Path | str,
    metrics: tuple[str, ...] = ("pr_auc", "roc_auc", "f1", "precision", "recall"),
) -> None:
    plot_df = comparison_df[["model", *metrics]].melt(
        id_vars="model", var_name="metric", value_name="score"
    )
    plt.figure(figsize=(10, 5.5))
    sns.barplot(data=plot_df, x="metric", y="score", hue="model")
    plt.ylim(0, 1.05)
    plt.title("Model Comparison Across Fraud-Detection Metrics (Validation, threshold=0.5)")
    plt.ylabel("Score")
    plt.xlabel("Metric")
    plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
