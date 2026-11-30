"""Plotting helpers for evaluation (PR/ROC curves, learning curves, confusion).

All figures are saved under ``reports/figures/`` and are safe to call in a headless
CI environment (matplotlib 'Agg' backend).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless-safe
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    precision_recall_curve,
    roc_curve,
)

from src.utils.common import ensure_dir, resolve  # noqa: E402


def _save(fig, path: str | Path) -> Path:
    path = resolve(path)
    ensure_dir(path.parent)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_pr_curves(scores_by_model: dict, y_true, out: str) -> Path:
    """Overlay precision-recall curves for every model (primary diagnostic)."""
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, scores in scores_by_model.items():
        p, r, _ = precision_recall_curve(y_true, scores)
        from sklearn.metrics import average_precision_score
        ap = average_precision_score(y_true, scores)
        ax.plot(r, p, label=f"{name} (AP={ap:.3f})")
    base = float(np.mean(y_true))
    ax.axhline(base, ls="--", c="grey", lw=1, label=f"baseline rate ({base:.3f})")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title("Precision–Recall curves"); ax.legend(loc="upper right")
    ax.grid(alpha=0.3)
    return _save(fig, out)


def plot_roc_curves(scores_by_model: dict, y_true, out: str) -> Path:
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, scores in scores_by_model.items():
        fpr, tpr, _ = roc_curve(y_true, scores)
        from sklearn.metrics import roc_auc_score
        auc = roc_auc_score(y_true, scores)
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], ls="--", c="grey", lw=1)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves"); ax.legend(loc="lower right"); ax.grid(alpha=0.3)
    return _save(fig, out)


def plot_learning_curve(history: dict, name: str, out: str) -> Path:
    fig, ax1 = plt.subplots(figsize=(6, 4))
    epochs = range(1, len(history.get("train_loss", [])) + 1)
    ax1.plot(epochs, history["train_loss"], c="tab:blue", label="train loss")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Train loss", color="tab:blue")
    ax1.tick_params(axis="y", labelcolor="tab:blue")
    val_key = "val_pr_auc" if "val_pr_auc" in history else "val_recon"
    if val_key in history:
        ax2 = ax1.twinx()
        ax2.plot(epochs, history[val_key], c="tab:orange", label=val_key)
        ax2.set_ylabel(val_key, color="tab:orange")
        ax2.tick_params(axis="y", labelcolor="tab:orange")
    fig.suptitle(f"Learning curve — {name}")
    return _save(fig, out)


def plot_reliability(curves: dict, out: str) -> Path:
    """Reliability diagram: predicted probability vs observed fraud fraction.

    `curves` maps a label -> (mean_pred, observed_frac) arrays. A perfectly
    calibrated model lies on the diagonal.
    """
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot([0, 1], [0, 1], ls="--", c="grey", lw=1, label="perfect")
    for label, (pred, obs) in curves.items():
        ax.plot(pred, obs, marker="o", ms=4, label=label)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed fraud fraction")
    ax.set_title("Reliability diagram (calibration)")
    ax.legend(loc="upper left"); ax.grid(alpha=0.3)
    return _save(fig, out)


def plot_confusion(y_true, y_pred, name: str, out: str) -> Path:
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, display_labels=["legit", "fraud"], ax=ax, colorbar=False
    )
    ax.set_title(f"Confusion matrix — {name}")
    return _save(fig, out)
