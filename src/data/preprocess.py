"""Data loading, train/val/test splitting and leakage-safe scaling.

Design choices (documented for the report):

* Features ``V1..V28`` are already PCA components produced by the dataset
  publishers; they are centred and comparable in scale, so we do **not** rescale
  them. Only ``Time`` and ``Amount`` are raw and get scaled.
* The scaler is **fit on the training split only** and then applied to
  validation/test. Fitting on the full dataset would leak test-set statistics.
* Splits are **stratified** on the label so the ~0.3% fraud rate is preserved in
  every split, which matters enormously under severe class imbalance.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler, StandardScaler

from src.utils.common import ensure_dir, resolve


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_dataframe(config: dict[str, Any]) -> pd.DataFrame:
    """Load the real dataset if present, otherwise the synthetic sample.

    Falling back to the sample keeps the whole pipeline runnable on any machine
    without the (restricted-redistribution) Kaggle download.
    """
    raw = resolve(config["data"]["raw_csv"])
    sample = resolve(config["data"]["sample_csv"])

    if raw.exists():
        df = pd.read_csv(raw)
        source = raw
    elif sample.exists():
        df = pd.read_csv(sample)
        source = sample
    else:
        raise FileNotFoundError(
            f"No dataset found. Expected {raw} or {sample}. "
            "Run `python -m data.generate_synthetic` to create sample data."
        )

    target = config["data"]["target_column"]
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' missing from {source}.")
    print(f"[data] loaded {len(df):,} rows from {source.name} "
          f"({int(df[target].sum()):,} fraud, {df[target].mean():.4%})")
    return df


# --------------------------------------------------------------------------- #
# Preprocessor
# --------------------------------------------------------------------------- #
class Preprocessor:
    """Fits on train, transforms consistently, and can be persisted for the demo."""

    def __init__(self, scale_columns: list[str], scaler_kind: str = "robust"):
        self.scale_columns = scale_columns
        self.scaler_kind = scaler_kind
        self.scaler = RobustScaler() if scaler_kind == "robust" else StandardScaler()
        self.feature_names_: list[str] | None = None

    def fit(self, X: pd.DataFrame) -> "Preprocessor":
        self.feature_names_ = list(X.columns)
        present = [c for c in self.scale_columns if c in X.columns]
        self.scaler.fit(X[present])
        self._present_scale_cols = present
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        if self.feature_names_ is None:
            raise RuntimeError("Preprocessor must be fit before transform().")
        X = X[self.feature_names_].copy()  # enforce column order
        X[self._present_scale_cols] = self.scaler.transform(X[self._present_scale_cols])
        return X.to_numpy(dtype=np.float32)

    def fit_transform(self, X: pd.DataFrame) -> np.ndarray:
        return self.fit(X).transform(X)

    def save(self, path: str | Path) -> None:
        path = resolve(path)
        ensure_dir(path.parent)
        joblib.dump(self, path)

    @staticmethod
    def load(path: str | Path) -> "Preprocessor":
        return joblib.load(resolve(path))


# --------------------------------------------------------------------------- #
# Splits
# --------------------------------------------------------------------------- #
@dataclass
class DataSplits:
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    feature_names: list[str]
    preprocessor: Preprocessor

    @property
    def n_features(self) -> int:
        return self.X_train.shape[1]

    @property
    def pos_weight(self) -> float:
        """n_negatives / n_positives on the training split (for weighted loss)."""
        pos = float(self.y_train.sum())
        neg = float(len(self.y_train) - pos)
        return neg / max(pos, 1.0)


def prepare_data(config: dict[str, Any]) -> DataSplits:
    """Full pipeline: load -> stratified split -> fit scaler on train -> transform."""
    df = load_dataframe(config)
    target = config["data"]["target_column"]
    stratify_flag = config["data"].get("stratify", True)
    seed = config.get("seed", 42)

    y = df[target].astype(int).to_numpy()
    X = df.drop(columns=[target])

    strat = y if stratify_flag else None
    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=config["data"]["test_size"],
        random_state=seed, stratify=strat,
    )
    strat_tmp = y_tmp if stratify_flag else None
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=config["data"]["val_size"],
        random_state=seed, stratify=strat_tmp,
    )

    pre = Preprocessor(
        scale_columns=config["data"]["scale_columns"],
        scaler_kind=config["preprocess"]["scaler"],
    )
    Xtr = pre.fit_transform(X_train)   # fit ONLY on train
    Xva = pre.transform(X_val)
    Xte = pre.transform(X_test)

    print(f"[data] split -> train {len(Xtr):,} | val {len(Xva):,} | test {len(Xte):,}")
    return DataSplits(
        X_train=Xtr, y_train=y_train,
        X_val=Xva, y_val=y_val,
        X_test=Xte, y_test=y_test,
        feature_names=list(X.columns),
        preprocessor=pre,
    )
