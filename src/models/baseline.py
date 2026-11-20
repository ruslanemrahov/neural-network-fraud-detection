"""Classical baselines to compare the neural networks against.

The assignment requires a simple baseline next to the neural model. We provide
two, both with ``class_weight='balanced'`` so they take the imbalance seriously:

* **Logistic Regression** — linear, fast, interpretable reference point.
* **Random Forest** — strong non-linear tabular baseline that is often hard to beat.

All models in the project share the same minimal interface so that
``evaluate.py`` can treat baselines and neural nets identically:
``fit(X, y)``, ``predict_proba(X) -> P(fraud)``, ``save(path)``, ``load(path)``.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from src.utils.common import ensure_dir, resolve


class SklearnModel:
    """Adapter giving any sklearn classifier the project's common interface."""

    def __init__(self, estimator, name: str):
        self.estimator = estimator
        self.name = name

    def fit(self, X: np.ndarray, y: np.ndarray) -> "SklearnModel":
        self.estimator.fit(X, y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return P(fraud) as a 1-D array."""
        return self.estimator.predict_proba(X)[:, 1]

    def save(self, path: str | Path) -> None:
        path = resolve(path)
        ensure_dir(path.parent)
        joblib.dump(self, path)

    @staticmethod
    def load(path: str | Path) -> "SklearnModel":
        return joblib.load(resolve(path))


def logistic_regression(seed: int = 42) -> SklearnModel:
    est = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",   # counteracts the imbalance
        C=1.0,
        n_jobs=-1,
        random_state=seed,
    )
    return SklearnModel(est, name="logistic_regression")


def random_forest(seed: int = 42) -> SklearnModel:
    est = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=seed,
    )
    return SklearnModel(est, name="random_forest")


BASELINES = {
    "logreg": logistic_regression,
    "rf": random_forest,
}
