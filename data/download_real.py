"""Download the REAL credit-card fraud dataset (no Kaggle account needed).

The canonical ULB dataset is mirrored on OpenML, which allows anonymous download.
This fetches it and writes it to ``data/creditcard.csv`` in the exact schema the
rest of the pipeline expects (``Time, V1..V28, Amount, Class``). Once the file
exists, every script uses it automatically instead of the synthetic fallback.

Run:  python -m data.download_real
"""
from __future__ import annotations

import sys

import pandas as pd

from src.utils.common import resolve

EXPECTED = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount", "Class"]


def _from_openml() -> pd.DataFrame:
    from sklearn.datasets import fetch_openml

    # OpenML dataset 1597 = "creditcard" (the ULB credit-card fraud data).
    bunch = fetch_openml(data_id=1597, as_frame=True, parser="auto")
    df = bunch.frame.copy()
    # Target column is "Class"; normalise to 0/1 ints.
    if "Class" not in df.columns and bunch.target is not None:
        df["Class"] = bunch.target
    df["Class"] = pd.to_numeric(df["Class"], errors="coerce").fillna(0).astype(int)
    # Keep the expected columns in order where available.
    cols = [c for c in EXPECTED if c in df.columns]
    missing = [c for c in EXPECTED if c not in df.columns]
    if missing:
        print(f"[download] note: columns not present and skipped: {missing}")
    return df[cols]


def main() -> None:
    out = resolve("data/creditcard.csv")
    print("[download] fetching the real ULB credit-card dataset from OpenML …")
    try:
        df = _from_openml()
    except Exception as exc:  # pragma: no cover - network dependent
        print(f"[download] FAILED: {exc}", file=sys.stderr)
        print("[download] Fall back to Kaggle (see data/README.md) or the synthetic "
              "generator: python -m data.generate_synthetic", file=sys.stderr)
        sys.exit(1)

    df.to_csv(out, index=False)
    n_fraud = int(df["Class"].sum())
    print(f"[download] wrote {len(df):,} rows -> {out}")
    print(f"[download] fraud: {n_fraud:,} ({df['Class'].mean():.4%}) | "
          f"columns: {len(df.columns)}")


if __name__ == "__main__":
    main()
