"""Tests for the neural model interfaces (Xaliq)."""
import numpy as np
import torch

from src.models.autoencoder import AutoEncoder
from src.models.mlp import MLP


def test_mlp_forward_shape():
    model = MLP(n_features=10, hidden_dims=[8, 4], dropout=0.0)
    x = torch.randn(5, 10)
    out = model(x)
    assert out.shape == (5, 1)


def test_mlp_predict_proba_in_unit_interval():
    model = MLP(n_features=10, hidden_dims=[8, 4], dropout=0.0)
    X = np.random.randn(20, 10).astype(np.float32)
    p = model.predict_proba(X)
    assert p.shape == (20,)
    assert np.all((p >= 0.0) & (p <= 1.0))


def test_autoencoder_reconstruction_shape():
    ae = AutoEncoder(n_features=12, hidden_dims=[8, 4])
    X = np.random.randn(16, 12).astype(np.float32)
    err = ae.reconstruction_error(X)
    assert err.shape == (16,)
    assert np.all(err >= 0.0)


def test_autoencoder_predict_proba_bounded():
    ae = AutoEncoder(n_features=12, hidden_dims=[8, 4])
    X = np.random.randn(30, 12).astype(np.float32)
    ae.calibrate(ae.reconstruction_error(X), percentile=99.0)
    p = ae.predict_proba(X)
    assert np.all((p >= 0.0) & (p <= 1.0))
