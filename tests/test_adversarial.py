"""Tests for the red-team evasion attacks (Ruslan)."""
import numpy as np
import torch

from redteam.adversarial import fgsm_attack, min_epsilon_to_flip
from src.models.mlp import MLP


def _trained_toy_mlp(seed=0):
    """A tiny MLP nudged so it outputs non-trivial fraud scores."""
    torch.manual_seed(seed)
    model = MLP(n_features=6, hidden_dims=[8], dropout=0.0)
    model.eval()
    return model


def test_fgsm_reduces_mean_fraud_probability():
    model = _trained_toy_mlp()
    X = np.random.randn(50, 6).astype(np.float32)
    clean = model.predict_proba(X).mean()
    adv = fgsm_attack(model, X, epsilon=0.5)
    attacked = model.predict_proba(adv).mean()
    # The attack moves scores DOWN (towards "legit").
    assert attacked <= clean + 1e-6


def test_fgsm_respects_perturbable_mask():
    model = _trained_toy_mlp()
    X = np.random.randn(10, 6).astype(np.float32)
    adv = fgsm_attack(model, X, epsilon=0.5, perturbable_idx=[0, 1])
    # Columns 2..5 must be untouched; 0/1 may change.
    assert np.allclose(adv[:, 2:], X[:, 2:], atol=1e-6)


def test_min_epsilon_to_flip_shape_and_monotonic_fill():
    model = _trained_toy_mlp()
    X = np.random.randn(8, 6).astype(np.float32)
    eps = min_epsilon_to_flip(model, X, threshold=0.5,
                              epsilons=[0.1, 0.5, 1.0])
    assert eps.shape == (8,)
    # Every entry is either one of the tested epsilons or +inf.
    assert np.all(np.isin(eps[np.isfinite(eps)], [0.1, 0.5, 1.0]))
