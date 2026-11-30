"""Tests for probability calibration (Cosqun)."""
import numpy as np

from src.utils.calibration import apply_calibrator, brier, fit_calibrator, reliability_curve


def _overconfident_scores(seed=0, n=4000):
    """Labels at ~10% rate with scores pushed toward 0/1 (poorly calibrated)."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.1).astype(int)
    base = rng.random(n)
    scores = np.where(y == 1, 0.5 + 0.5 * base, 0.5 * base)  # ranks ok, probs off
    return y, scores


def test_calibration_improves_brier():
    y, scores = _overconfident_scores()
    cal = fit_calibrator(scores, y, method="isotonic")
    calibrated = apply_calibrator(cal, scores)
    assert brier(y, calibrated) <= brier(y, scores)


def test_calibrated_scores_in_unit_interval():
    y, scores = _overconfident_scores(seed=1)
    cal = fit_calibrator(scores, y, method="isotonic")
    out = apply_calibrator(cal, scores)
    assert np.all((out >= 0.0) & (out <= 1.0))


def test_platt_method_runs():
    y, scores = _overconfident_scores(seed=2)
    cal = fit_calibrator(scores, y, method="platt")
    out = apply_calibrator(cal, scores)
    assert out.shape == scores.shape
    assert np.all((out >= 0.0) & (out <= 1.0))


def test_reliability_curve_shapes():
    y, scores = _overconfident_scores(seed=3)
    centres, observed, weight = reliability_curve(y, scores, n_bins=10)
    assert len(centres) == len(observed) == len(weight)
    assert np.all((observed >= 0.0) & (observed <= 1.0))
    assert abs(weight.sum() - 1.0) < 1e-6
