"""Probability calibration for the fraud models.

Raw model outputs are good *rankings* but poor *probabilities*: the MLP trained
with a large `pos_weight` pushes scores towards 0/1, so a "score" of 0.9 does not
mean "90% likely fraud", and the chosen threshold ends up near 1.0. Calibration
maps raw scores to honest probabilities, which (a) makes the threshold meaningful
and (b) lets analysts trust the number.

We fit the calibrator on the **validation** split and apply it to test — never the
other way round. Isotonic regression is the default (non-parametric, monotonic, so
it preserves ranking and therefore PR-AUC/ROC-AUC); Platt scaling (a logistic fit)
is available for small validation sets.
"""
from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss


def fit_calibrator(scores: np.ndarray, y: np.ndarray, method: str = "isotonic"):
    """Fit a calibrator mapping raw scores -> calibrated P(fraud) on validation."""
    scores = np.asarray(scores, dtype=float).ravel()
    y = np.asarray(y, dtype=int).ravel()
    if method == "platt":
        cal = LogisticRegression(max_iter=1000)
        cal.fit(scores.reshape(-1, 1), y)
        return ("platt", cal)
    cal = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    cal.fit(scores, y)
    return ("isotonic", cal)


def apply_calibrator(calibrator, scores: np.ndarray) -> np.ndarray:
    """Apply a fitted calibrator, returning probabilities in [0, 1]."""
    kind, model = calibrator
    scores = np.asarray(scores, dtype=float).ravel()
    if kind == "platt":
        return model.predict_proba(scores.reshape(-1, 1))[:, 1]
    return np.clip(model.predict(scores), 0.0, 1.0)


def reliability_curve(y: np.ndarray, scores: np.ndarray, n_bins: int = 10):
    """Return (bin_centres, observed_fraction, bin_weight) for a reliability plot."""
    y = np.asarray(y, dtype=int).ravel()
    scores = np.asarray(scores, dtype=float).ravel()
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(scores, bins) - 1, 0, n_bins - 1)
    centres, observed, weight = [], [], []
    for b in range(n_bins):
        mask = idx == b
        if mask.sum() == 0:
            continue
        centres.append(scores[mask].mean())
        observed.append(y[mask].mean())
        weight.append(mask.mean())
    return np.array(centres), np.array(observed), np.array(weight)


def brier(y: np.ndarray, scores: np.ndarray) -> float:
    """Brier score (mean squared error of probabilities); lower is better."""
    return float(brier_score_loss(np.asarray(y, int).ravel(),
                                  np.asarray(scores, float).ravel()))
