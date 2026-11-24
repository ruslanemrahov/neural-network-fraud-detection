"""Synthetic fraud dataset generator.

Why this exists
---------------
The real benchmark (Kaggle *creditcard.csv*, ULB) cannot be redistributed inside
this repository and requires a Kaggle login to download. To keep the project
**reproducible on any machine**, this module fabricates a dataset with the *same
schema* (``Time``, ``V1..V28``, ``Amount``, ``Class``) and the *same character*
(severe class imbalance, partially separable classes).

It writes two files:

* ``data/creditcard.csv``        — full dataset (git-ignored) for local training;
  the rest of the pipeline automatically prefers this file when it exists.
* ``data/sample_transactions.csv`` — a small, committed sample so a fresh clone,
  the demo and CI work with no download and no generation step.

The data is **fully synthetic and non-sensitive** — no real cardholders.

Run: ``python -m data.generate_synthetic``
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from src.utils.common import load_config, resolve, set_seed

# Indices of the PCA features given a fraud-specific mean shift. In the real
# dataset V10, V12, V14, V17 are among the most discriminative; we mimic that.
# The shifts are deliberately MODEST (~1 standardised unit) so the classes overlap
# substantially — a realistic, non-trivial problem rather than a separable toy.
_DISCRIMINATIVE = {10: -1.6, 12: -1.8, 14: -2.0, 17: -1.3, 4: 1.2}
_SECONDS_IN_TWO_DAYS = 172_792  # matches the real dataset's Time range


def generate(
    n_samples: int,
    fraud_ratio: float,
    n_pca: int = 28,
    seed: int = 42,
) -> pd.DataFrame:
    """Return a DataFrame with columns Time, V1..Vn_pca, Amount, Class."""
    rng = np.random.default_rng(seed)
    n_fraud = max(1, int(round(n_samples * fraud_ratio)))
    n_legit = n_samples - n_fraud

    # --- legitimate transactions ------------------------------------------- #
    legit = rng.standard_normal((n_legit, n_pca))
    legit_amount = rng.lognormal(mean=3.0, sigma=1.1, size=n_legit)  # ~ €20 median

    # --- fraudulent transactions ------------------------------------------- #
    # Slightly wider Gaussian (fraud is more erratic) with modest mean shifts on a
    # few features, so legit and fraud overlap heavily — the model must work for it.
    fraud = rng.standard_normal((n_fraud, n_pca)) * 1.15
    for idx, shift in _DISCRIMINATIVE.items():
        if idx < n_pca:
            fraud[:, idx] += shift
    # Fraud amounts lean a little lower (card-testing) with a modest heavy tail,
    # but overlap the legit amount distribution — only weakly discriminative.
    small = rng.lognormal(mean=2.3, sigma=1.0, size=n_fraud)
    large = rng.lognormal(mean=4.2, sigma=1.0, size=n_fraud)
    pick_large = rng.random(n_fraud) < 0.25
    fraud_amount = np.where(pick_large, large, small)

    X = np.vstack([legit, fraud])
    amount = np.concatenate([legit_amount, fraud_amount])
    y = np.concatenate([np.zeros(n_legit, dtype=int), np.ones(n_fraud, dtype=int)])
    time = rng.uniform(0, _SECONDS_IN_TWO_DAYS, size=n_samples)

    cols = {"Time": time}
    for j in range(n_pca):
        cols[f"V{j + 1}"] = X[:, j]
    cols["Amount"] = amount
    cols["Class"] = y

    df = pd.DataFrame(cols)
    # Shuffle so classes are interleaved (as in a real transaction stream).
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df.round(5)


def main() -> None:
    cfg = load_config()
    parser = argparse.ArgumentParser(description="Generate synthetic fraud data.")
    parser.add_argument("--n", type=int, default=cfg["synthetic"]["n_samples"])
    parser.add_argument("--fraud-ratio", type=float,
                        default=cfg["synthetic"]["fraud_ratio"])
    parser.add_argument("--seed", type=int, default=cfg.get("seed", 42))
    parser.add_argument("--sample-rows", type=int, default=8000,
                        help="Rows in the committed small sample file.")
    args = parser.parse_args()
    set_seed(args.seed)

    n_pca = cfg["synthetic"]["n_pca_features"]

    # Full dataset -> data/creditcard.csv (git-ignored, used for local training)
    full = generate(args.n, args.fraud_ratio, n_pca, args.seed)
    full_path = resolve(cfg["data"]["raw_csv"])
    full.to_csv(full_path, index=False)
    print(f"[gen] wrote {len(full):,} rows -> {full_path} "
          f"({int(full['Class'].sum())} fraud, {full['Class'].mean():.4%})")

    # Small committed sample. A slightly elevated fraud rate keeps it learnable
    # with far fewer rows (documented limitation of the sample).
    sample_ratio = max(args.fraud_ratio, 0.006)
    sample = generate(args.sample_rows, sample_ratio, n_pca, args.seed + 1)
    sample_path = resolve(cfg["data"]["sample_csv"])
    sample.to_csv(sample_path, index=False)
    print(f"[gen] wrote {len(sample):,} rows -> {sample_path} "
          f"({int(sample['Class'].sum())} fraud, {sample['Class'].mean():.4%})")


if __name__ == "__main__":
    main()
