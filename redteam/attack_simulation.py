"""Red-team attack simulation and failure-case analysis for the fraud MLP.

Runnable end-to-end evaluation of how robust the trained supervised model is to a
white-box attacker who tries to disguise fraudulent transactions as legitimate.

What it reports
---------------
* Clean detection rate on real test frauds (recall at the operating threshold).
* Post-attack detection rate and *evasion rate* under FGSM at several epsilons and
  under a stronger PGD attack.
* Failure cases: (a) frauds the clean model already misses, and (b) the frauds that
  are easiest to evade (smallest perturbation needed to flip the decision).

Run:  python -m redteam.attack_simulation
Requires a trained MLP (``python -m src.train --model mlp``).
"""
from __future__ import annotations

import json
import sys

import numpy as np

from redteam.adversarial import (
    evasion_rate,
    fgsm_attack,
    min_epsilon_to_flip,
    pgd_attack,
)
from src.data.preprocess import prepare_data
from src.models.mlp import MLP
from src.utils.common import ensure_dir, load_config, resolve, set_seed

FGSM_EPSILONS = [0.05, 0.1, 0.2, 0.5, 1.0]


def _load_threshold(default: float = 0.5) -> float:
    hist = resolve("outputs/history_mlp.json")
    if hist.exists():
        with open(hist, "r", encoding="utf-8") as fh:
            return float(json.load(fh).get("threshold", default))
    return default


def main() -> None:
    cfg = load_config()
    set_seed(cfg.get("seed", 42))

    mlp_path = resolve(cfg["paths"]["artifacts"]) / "mlp.pt"
    if not mlp_path.exists():
        print("[redteam] No trained MLP found at artifacts/mlp.pt.")
        print("[redteam] Train it first:  python -m src.train --model mlp")
        sys.exit(0)

    model = MLP.load(mlp_path,
                     hidden_dims=cfg["mlp"]["hidden_dims"],
                     dropout=cfg["mlp"]["dropout"])
    threshold = _load_threshold()

    # Reproduce the exact same splits, then target the TRUE frauds in the test set.
    splits = prepare_data(cfg)
    X_fraud = splits.X_test[splits.y_test == 1]
    if len(X_fraud) == 0:
        print("[redteam] No fraud samples in the test split; cannot run evasion.")
        sys.exit(0)

    clean_scores = model.predict_proba(X_fraud)
    clean_detected = clean_scores >= threshold
    clean_detection_rate = float(np.mean(clean_detected))
    n_fraud = len(X_fraud)

    print(f"\n[redteam] threshold = {threshold:.4f} | test frauds = {n_fraud}")
    print(f"[redteam] clean detection rate (recall) = {clean_detection_rate:.3f}")
    print(f"[redteam] clean false negatives         = {int((~clean_detected).sum())}\n")

    # --- FGSM sweep -------------------------------------------------------- #
    print(f"{'attack':<16}{'eps':>6}{'detect_rate':>14}{'evasion_rate':>14}")
    print("-" * 50)
    fgsm_results = []
    for eps in FGSM_EPSILONS:
        adv = fgsm_attack(model, X_fraud, eps)
        adv_scores = model.predict_proba(adv)
        det = float(np.mean(adv_scores >= threshold))
        eva = evasion_rate(model, adv, threshold)
        fgsm_results.append({"epsilon": eps, "detection_rate": det, "evasion_rate": eva})
        print(f"{'FGSM':<16}{eps:>6.2f}{det:>14.3f}{eva:>14.3f}")

    # --- PGD (stronger) ---------------------------------------------------- #
    pgd_eps = 0.3
    adv_pgd = pgd_attack(model, X_fraud, epsilon=pgd_eps, alpha=0.05, steps=20)
    pgd_det = float(np.mean(model.predict_proba(adv_pgd) >= threshold))
    pgd_eva = evasion_rate(model, adv_pgd, threshold)
    print(f"{'PGD(20 steps)':<16}{pgd_eps:>6.2f}{pgd_det:>14.3f}{pgd_eva:>14.3f}")

    # --- failure-case analysis -------------------------------------------- #
    eps_to_flip = min_epsilon_to_flip(model, X_fraud, threshold,
                                      epsilons=[0.05, 0.1, 0.2, 0.5, 1.0, 2.0])
    never_flip = int(np.isinf(eps_to_flip).sum())
    finite = eps_to_flip[np.isfinite(eps_to_flip)]
    easiest = float(np.min(finite)) if finite.size else None
    median_eps = float(np.median(finite)) if finite.size else None

    print("\n[redteam] failure-case analysis")
    print(f"  clean false negatives (missed frauds): {int((~clean_detected).sum())}")
    print(f"  frauds evadable within eps<=2.0:       {n_fraud - never_flip}/{n_fraud}")
    print(f"  robust frauds (never flipped):         {never_flip}")
    if easiest is not None:
        print(f"  easiest fraud to evade: eps={easiest:.2f} | median flip eps={median_eps:.2f}")

    report = {
        "threshold": threshold,
        "n_test_frauds": n_fraud,
        "clean_detection_rate": clean_detection_rate,
        "clean_false_negatives": int((~clean_detected).sum()),
        "fgsm": fgsm_results,
        "pgd": {"epsilon": pgd_eps, "detection_rate": pgd_det, "evasion_rate": pgd_eva},
        "failure_cases": {
            "evadable_within_eps2": n_fraud - never_flip,
            "robust_frauds": never_flip,
            "easiest_flip_epsilon": easiest,
            "median_flip_epsilon": median_eps,
        },
    }
    out = ensure_dir(resolve(cfg["paths"]["outputs"])) / "redteam_report.json"
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print(f"\n[redteam] report written -> {out}")


if __name__ == "__main__":
    main()
