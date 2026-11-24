"""Gradient-based evasion attacks against the supervised fraud MLP.

Why this matters
----------------
A fraud detector is an adversarial system: whoever commits fraud actively tries to
look legitimate. These attacks probe the robustness of the trained MLP by asking a
concrete question — *how small a change to a transaction's features is enough to
flip the model's decision from "fraud" to "legit"?*

The attacker's goal here is **evasion**: take a transaction the model correctly
flags as fraud and perturb it so the predicted fraud probability drops below the
operating threshold. We implement the two canonical white-box attacks:

* **FGSM** (Fast Gradient Sign Method, Goodfellow et al. 2015) — a single step in
  the direction that most decreases the fraud score.
* **PGD** (Projected Gradient Descent, Madry et al. 2018) — the iterative,
  stronger version, projected back into an L-infinity ball of radius ``epsilon``.

A realistic attacker cannot move every PCA component freely, so ``perturbable_idx``
restricts the attack to a subset of features. The resulting *evasion rate* and the
*minimum epsilon to flip* are robustness metrics reported by
``attack_simulation.py``.

Everything operates in the already-scaled feature space produced by the project's
``Preprocessor`` (so epsilon is measured in standardised units).
"""
from __future__ import annotations

import numpy as np
import torch


def _to_tensor(X: np.ndarray, device) -> torch.Tensor:
    t = torch.as_tensor(np.asarray(X), dtype=torch.float32)
    return t.to(device) if device is not None else t


def _perturb_mask(n_features: int, perturbable_idx, device) -> torch.Tensor | None:
    """Return a 0/1 mask over features, or None if all features are perturbable."""
    if perturbable_idx is None:
        return None
    mask = torch.zeros(n_features, dtype=torch.float32)
    mask[list(perturbable_idx)] = 1.0
    return mask.to(device) if device is not None else mask


def fgsm_attack(
    model,
    X: np.ndarray,
    epsilon: float,
    perturbable_idx: list[int] | None = None,
) -> np.ndarray:
    """One-step FGSM evasion attack.

    The attacker wants a fraud to be scored as *legit*, i.e. to DECREASE the fraud
    probability. We therefore step against the gradient of the fraud probability:

        x_adv = x - epsilon * sign(d sigmoid(logit) / d x)

    Args:
        model: trained MLP (``forward`` returns a single logit per row).
        X: feature matrix (numpy, already scaled).
        epsilon: L-infinity perturbation budget (standardised units).
        perturbable_idx: columns the attacker may change; others are frozen.

    Returns:
        Adversarial feature matrix as a numpy array (same shape as ``X``).
    """
    model.eval()
    device = next(model.parameters()).device
    x = _to_tensor(X, device).clone().requires_grad_(True)

    prob = torch.sigmoid(model(x))          # P(fraud)
    model.zero_grad(set_to_none=True)
    prob.sum().backward()                    # d(sum P)/dx = per-row gradient of P

    grad_sign = x.grad.detach().sign()
    mask = _perturb_mask(x.shape[1], perturbable_idx, device)
    if mask is not None:
        grad_sign = grad_sign * mask

    x_adv = (x.detach() - epsilon * grad_sign)
    return x_adv.cpu().numpy()


def pgd_attack(
    model,
    X: np.ndarray,
    epsilon: float,
    alpha: float = 0.05,
    steps: int = 20,
    perturbable_idx: list[int] | None = None,
) -> np.ndarray:
    """Iterative PGD evasion attack, projected into the L-inf epsilon ball.

    Stronger than FGSM: takes ``steps`` small steps of size ``alpha`` against the
    fraud probability, re-projecting into ``[x0 - epsilon, x0 + epsilon]`` after
    each step.
    """
    model.eval()
    device = next(model.parameters()).device
    x0 = _to_tensor(X, device)
    mask = _perturb_mask(x0.shape[1], perturbable_idx, device)

    # Random start inside the ball (standard for PGD), masked to perturbable cols.
    noise = torch.empty_like(x0).uniform_(-epsilon, epsilon)
    if mask is not None:
        noise = noise * mask
    x = (x0 + noise).clone().detach()

    for _ in range(steps):
        x.requires_grad_(True)
        prob = torch.sigmoid(model(x))
        model.zero_grad(set_to_none=True)
        prob.sum().backward()
        step = alpha * x.grad.detach().sign()
        if mask is not None:
            step = step * mask
        x = (x.detach() - step)                       # decrease fraud probability
        # Project back into the L-inf ball around x0.
        x = torch.max(torch.min(x, x0 + epsilon), x0 - epsilon).detach()

    return x.cpu().numpy()


def evasion_rate(model, X_adv: np.ndarray, threshold: float) -> float:
    """Fraction of (originally fraudulent) rows now scored below ``threshold``.

    A high evasion rate means the attack successfully hid fraud from the model.
    """
    scores = model.predict_proba(X_adv)
    if len(scores) == 0:
        return 0.0
    return float(np.mean(scores < threshold))


def min_epsilon_to_flip(
    model,
    X: np.ndarray,
    threshold: float,
    epsilons: list[float] | None = None,
    perturbable_idx: list[int] | None = None,
) -> np.ndarray:
    """For each row, the smallest tested FGSM epsilon that evades detection.

    Returns an array of the same length as ``X``; entries that never flip within
    the tested range are set to ``np.inf``. Smaller values = easier to evade.
    """
    epsilons = epsilons or [0.05, 0.1, 0.2, 0.5, 1.0, 2.0]
    result = np.full(len(X), np.inf, dtype=float)
    for eps in sorted(epsilons):
        adv = fgsm_attack(model, X, eps, perturbable_idx=perturbable_idx)
        scores = model.predict_proba(adv)
        flipped = (scores < threshold) & np.isinf(result)
        result[flipped] = eps
    return result
