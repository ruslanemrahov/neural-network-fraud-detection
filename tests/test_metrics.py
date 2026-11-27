"""Tests for the imbalance-aware metrics (Cosqun)."""
import numpy as np

from src.utils.metrics import (
    compute_metrics,
    precision_at_k,
    pr_auc,
    select_threshold,
)


def test_pr_auc_perfect_ranking():
    y = np.array([0, 0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.9, 0.95])  # frauds rank highest
    assert pr_auc(y, scores) == 1.0


def test_pr_auc_random_is_near_base_rate():
    rng = np.random.default_rng(0)
    y = (rng.random(2000) < 0.1).astype(int)
    scores = rng.random(2000)  # uninformative
    assert abs(pr_auc(y, scores) - y.mean()) < 0.05


def test_precision_at_k():
    y = np.array([1, 1, 0, 0, 0])
    scores = np.array([0.9, 0.8, 0.7, 0.2, 0.1])
    assert precision_at_k(y, scores, k=2) == 1.0
    assert precision_at_k(y, scores, k=4) == 0.5


def test_compute_metrics_shapes_and_range():
    y = np.array([0, 0, 1, 1, 0, 1])
    scores = np.array([0.2, 0.4, 0.8, 0.6, 0.1, 0.9])
    m = compute_metrics(y, scores, threshold=0.5)
    assert 0.0 <= m.pr_auc <= 1.0
    assert 0.0 <= m.precision <= 1.0
    assert m.tp + m.fn == int(y.sum())


def test_select_threshold_returns_valid_threshold():
    y = np.array([0, 0, 0, 1, 1, 1])
    scores = np.array([0.1, 0.2, 0.45, 0.55, 0.8, 0.9])
    thr = select_threshold(y, scores, strategy="max_f1")
    assert 0.0 <= thr <= 1.0
