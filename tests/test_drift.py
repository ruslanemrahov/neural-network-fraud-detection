"""Tests for PSI drift detection (Cosqun)."""
import numpy as np

from monitoring.drift_monitor import classify_drift, psi


def test_psi_identical_distributions_near_zero():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(5000)
    # Comparing a distribution to an independent draw of itself -> tiny PSI.
    y = rng.standard_normal(5000)
    assert psi(x, y) < 0.1


def test_psi_shifted_distribution_is_large():
    rng = np.random.default_rng(1)
    ref = rng.standard_normal(5000)
    cur = rng.standard_normal(5000) + 3.0   # strong shift
    assert psi(ref, cur) > 0.25


def test_psi_monotonic_in_shift():
    rng = np.random.default_rng(2)
    ref = rng.standard_normal(5000)
    small = psi(ref, rng.standard_normal(5000) + 0.5)
    large = psi(ref, rng.standard_normal(5000) + 2.0)
    assert large > small


def test_classify_drift_thresholds():
    assert classify_drift(0.05) == "stable"
    assert classify_drift(0.15) == "warn"
    assert classify_drift(0.40) == "alert"
