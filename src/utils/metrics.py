"""Evaluation metrics appropriate for severe class imbalance.

Accuracy is deliberately **not** the headline. Under a 0.3% fraud rate the model
is judged on:

* **PR-AUC (Average Precision)** — the primary metric; summarises the
  precision/recall trade-off where the positive class is rare.
* **ROC-AUC** — secondary, threshold-free ranking quality.
* **Precision / Recall / F1** at a chosen operating threshold.
* **Precision@k** — precision among the k highest-risk transactions, i.e. what an
  analyst actually experiences when reviewing the top alerts.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


@dataclass
class Metrics:
    pr_auc: float          # Average Precision — PRIMARY
    roc_auc: float
    precision: float
    recall: float
    f1: float
    threshold: float
    precision_at_100: float
    tp: int
    fp: int
    fn: int
    tn: int

    def to_dict(self) -> dict:
        return asdict(self)

    def summary(self) -> str:
        return (f"PR-AUC={self.pr_auc:.4f}  ROC-AUC={self.roc_auc:.4f}  "
                f"P={self.precision:.3f}  R={self.recall:.3f}  F1={self.f1:.3f}  "
                f"@thr={self.threshold:.3f}  P@100={self.precision_at_100:.3f}")


def pr_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Average Precision — the project's primary metric."""
    return float(average_precision_score(y_true, scores))


def roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    return float(roc_auc_score(y_true, scores))


def precision_at_k(y_true: np.ndarray, scores: np.ndarray, k: int = 100) -> float:
    """Precision among the k highest-scoring samples."""
    k = min(k, len(scores))
    if k == 0:
        return 0.0
    top = np.argsort(scores)[::-1][:k]
    return float(np.mean(y_true[top]))


def compute_metrics(
    y_true: np.ndarray, scores: np.ndarray, threshold: float
) -> Metrics:
    """All metrics at a given decision threshold."""
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=float)
    y_pred = (scores >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

    return Metrics(
        pr_auc=pr_auc(y_true, scores),
        roc_auc=roc_auc(y_true, scores),
        precision=float(prec),
        recall=float(rec),
        f1=float(f1),
        threshold=float(threshold),
        precision_at_100=precision_at_k(y_true, scores, 100),
        tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn),
    )


def select_threshold(
    y_true: np.ndarray,
    scores: np.ndarray,
    strategy: str = "max_f1",
    min_precision: float = 0.90,
) -> float:
    """Pick a decision threshold on validation scores.

    Strategies:
        max_f1               -> threshold maximising F1.
        recall_at_precision  -> highest recall subject to precision >= min_precision.
        youden               -> maximise (recall - fpr) proxy via (precision+recall).
    """
    y_true = np.asarray(y_true).astype(int)
    precisions, recalls, thresholds = precision_recall_curve(y_true, scores)
    # precision_recall_curve returns len(thresholds) = len(precisions) - 1
    precisions, recalls = precisions[:-1], recalls[:-1]
    if len(thresholds) == 0:
        return 0.5

    if strategy == "recall_at_precision":
        ok = precisions >= min_precision
        if ok.any():
            idx = np.argmax(recalls * ok)  # best recall among precise-enough points
            return float(thresholds[idx])
        # fall through to max_f1 if the precision target is unattainable
        strategy = "max_f1"

    if strategy == "youden":
        score = precisions + recalls
    else:  # max_f1 (default)
        denom = precisions + recalls
        score = np.where(denom > 0, 2 * precisions * recalls / denom, 0.0)

    return float(thresholds[int(np.argmax(score))])
