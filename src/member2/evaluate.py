"""Model evaluation functions for the Member 2 neural network pipeline."""

import json
import logging
from pathlib import Path
from typing import Any, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

logger = logging.getLogger(__name__)


def calculate_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Calculate a comprehensive set of binary classification metrics.

    If y_prob is provided but y_pred is not aligned with threshold,
    y_pred is recomputed from y_prob using the given threshold.

    Handles edge cases where only one class is present in y_true by
    logging warnings and returning None for metrics that require both classes.
    """
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()

    if y_prob is not None:
        y_prob = np.asarray(y_prob).ravel()
        y_pred = (y_prob >= threshold).astype(int)

    unique_classes = np.unique(y_true)
    single_class = len(unique_classes) < 2

    if single_class:
        logger.warning(
            "Only class %s present in y_true. Metrics requiring both "
            "classes will be set to None.",
            unique_classes,
        )

    metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "threshold": threshold,
    }

    if single_class:
        metrics["precision"] = None
        metrics["recall"] = None
        metrics["f1_score"] = None
    else:
        metrics["precision"] = float(
            precision_score(y_true, y_pred, zero_division=0)
        )
        metrics["recall"] = float(
            recall_score(y_true, y_pred, zero_division=0)
        )
        metrics["f1_score"] = float(
            f1_score(y_true, y_pred, zero_division=0)
        )

    if y_prob is not None and not single_class:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob))
        metrics["pr_auc"] = float(average_precision_score(y_true, y_prob))
    else:
        metrics["roc_auc"] = None
        metrics["pr_auc"] = None
        if y_prob is None:
            logger.warning("y_prob not provided; ROC-AUC and PR-AUC set to None.")

    cm = confusion_matrix(y_true, y_pred)
    metrics["confusion_matrix"] = cm.tolist()

    if not single_class:
        metrics["classification_report"] = classification_report(
            y_true, y_pred, output_dict=True, zero_division=0
        )

    logger.info(
        "Metrics calculated — Accuracy: %.4f, F1: %s, ROC-AUC: %s",
        metrics["accuracy"],
        f"{metrics['f1_score']:.4f}" if metrics["f1_score"] is not None else "N/A",
        f"{metrics['roc_auc']:.4f}" if metrics["roc_auc"] is not None else "N/A",
    )
    return metrics


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Plot a confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))

    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)

    labels = ["No Failure (0)", "Failure (1)"]
    tick_marks = np.arange(len(labels))
    ax.set(
        xticks=tick_marks,
        yticks=tick_marks,
        xticklabels=labels,
        yticklabels=labels,
        xlabel="Predicted Label",
        ylabel="True Label",
        title="Confusion Matrix",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    fig.tight_layout()
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Confusion matrix saved to %s", save_path)
    return fig


def plot_roc_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Plot the Receiver Operating Characteristic curve."""
    y_true = np.asarray(y_true).ravel()
    y_prob = np.asarray(y_prob).ravel()

    if len(np.unique(y_true)) < 2:
        logger.warning("Cannot plot ROC curve with only one class present.")
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "ROC curve requires both classes", ha="center")
        return fig

    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc_val = roc_auc_score(y_true, y_prob)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr, tpr, lw=2, label=f"ROC curve (AUC = {auc_val:.4f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random classifier")
    ax.set(
        xlim=[0.0, 1.0],
        ylim=[0.0, 1.05],
        xlabel="False Positive Rate",
        ylabel="True Positive Rate",
        title="Receiver Operating Characteristic",
    )
    ax.legend(loc="lower right")
    fig.tight_layout()

    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("ROC curve saved to %s", save_path)
    return fig


def plot_precision_recall_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Plot the Precision-Recall curve."""
    y_true = np.asarray(y_true).ravel()
    y_prob = np.asarray(y_prob).ravel()

    if len(np.unique(y_true)) < 2:
        logger.warning(
            "Cannot plot precision-recall curve with only one class present."
        )
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "PR curve requires both classes", ha="center")
        return fig

    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    ap = average_precision_score(y_true, y_prob)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(recall, precision, lw=2, label=f"PR curve (AP = {ap:.4f})")

    baseline = y_true.mean()
    ax.axhline(y=baseline, color="k", linestyle="--", lw=1, label="Baseline")

    ax.set(
        xlim=[0.0, 1.0],
        ylim=[0.0, 1.05],
        xlabel="Recall",
        ylabel="Precision",
        title="Precision-Recall Curve",
    )
    ax.legend(loc="upper right")
    fig.tight_layout()

    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Precision-recall curve saved to %s", save_path)
    return fig


def plot_training_history(
    history: dict[str, list[float]],
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Plot training and validation loss and accuracy from a Keras history dict."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax_loss = axes[0]
    ax_loss.plot(history["loss"], label="Training Loss")
    if "val_loss" in history:
        ax_loss.plot(history["val_loss"], label="Validation Loss")
    ax_loss.set(xlabel="Epoch", ylabel="Loss", title="Training & Validation Loss")
    ax_loss.legend()

    ax_acc = axes[1]
    acc_key = "accuracy" if "accuracy" in history else "acc"
    val_acc_key = "val_accuracy" if "val_accuracy" in history else "val_acc"

    if acc_key in history:
        ax_acc.plot(history[acc_key], label="Training Accuracy")
    if val_acc_key in history:
        ax_acc.plot(history[val_acc_key], label="Validation Accuracy")
    ax_acc.set(
        xlabel="Epoch", ylabel="Accuracy", title="Training & Validation Accuracy"
    )
    ax_acc.legend()

    fig.tight_layout()

    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Training history plot saved to %s", save_path)
    return fig


def save_metrics(metrics: dict[str, Any], save_path: str | Path) -> None:
    """Save evaluation metrics to a JSON file."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    serializable = {}
    for key, value in metrics.items():
        if isinstance(value, np.ndarray):
            serializable[key] = value.tolist()
        elif isinstance(value, (np.integer, np.floating)):
            serializable[key] = value.item()
        else:
            serializable[key] = value

    with open(save_path, "w") as f:
        json.dump(serializable, f, indent=2)
    logger.info("Metrics saved to %s", save_path)


def compare_models(
    results: dict[str, dict[str, Any]],
    save_path: Optional[str | Path] = None,
) -> pd.DataFrame:
    """Compare evaluation metrics across multiple models.

    Args:
        results: Mapping of model name to its metrics dict
                 (as returned by calculate_metrics).
        save_path: Optional path to save the comparison as CSV.

    Returns:
        A DataFrame with models as rows and metric names as columns.
    """
    comparison_keys = [
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "roc_auc",
        "pr_auc",
    ]
    rows = {}
    for model_name, metrics in results.items():
        rows[model_name] = {k: metrics.get(k) for k in comparison_keys}

    df = pd.DataFrame.from_dict(rows, orient="index")
    df.index.name = "model"
    logger.info("Model comparison:\n%s", df.to_string())

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(save_path)
        logger.info("Model comparison saved to %s", save_path)

    return df
