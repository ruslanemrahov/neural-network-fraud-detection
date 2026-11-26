"""Tests for leakage-safe preprocessing (Xaliq)."""
import numpy as np
import pandas as pd

from src.data.preprocess import Preprocessor


def _toy_frame(n=200, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "Time": rng.uniform(0, 1000, n),
        "V1": rng.standard_normal(n),
        "V2": rng.standard_normal(n),
        "Amount": rng.lognormal(3, 1, n),
    })


def test_only_scale_columns_are_transformed():
    train = _toy_frame(seed=1)
    pre = Preprocessor(scale_columns=["Time", "Amount"], scaler_kind="robust").fit(train)
    out = pre.transform(train)
    cols = pre.feature_names_
    # V1/V2 must pass through unchanged; Time/Amount must change.
    for v in ("V1", "V2"):
        j = cols.index(v)
        assert np.allclose(out[:, j], train[v].to_numpy(), atol=1e-5)
    j_amt = cols.index("Amount")
    assert not np.allclose(out[:, j_amt], train["Amount"].to_numpy())


def test_scaler_fit_on_train_only_no_leakage():
    train = _toy_frame(seed=2)
    test = _toy_frame(seed=99)  # different distribution draw
    pre = Preprocessor(scale_columns=["Time", "Amount"]).fit(train)
    # RobustScaler centres on the TRAIN median -> transformed train median ~ 0.
    tr = pre.transform(train)
    j = pre.feature_names_.index("Amount")
    assert abs(np.median(tr[:, j])) < 1e-6
    # Test transform uses train stats, so its median is generally not exactly 0.
    te = pre.transform(test)
    assert te.shape[1] == tr.shape[1]


def test_column_order_is_enforced():
    train = _toy_frame(seed=3)
    pre = Preprocessor(scale_columns=["Time", "Amount"]).fit(train)
    shuffled = train[["Amount", "V2", "Time", "V1"]]  # wrong order
    out = pre.transform(shuffled)
    assert out.shape == (len(train), 4)
    assert out.dtype == np.float32
