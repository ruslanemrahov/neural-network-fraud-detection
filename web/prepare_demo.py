"""Pre-bake a small, committable demo set for the real-time web app.

The web server must not do heavy work on startup (scoring 200k+ rows to pick a
threshold is slow and, in sandboxes, can get the process killed). So we do it
once, offline, here:

  1. Load the real ULB dataset and reproduce the exact training split
     (stratified, seed 42, test_size 0.20) — so the demo streams only HELD-OUT
     transactions the models never saw.
  2. Choose each model's operating threshold (max-F1) on the NON-test portion,
     so the decision point never peeks at the streamed rows.
  3. Write a compact sample (all held-out frauds + a random slice of held-out
     legit) to web/demo_data.csv, plus web/demo_meta.json with the thresholds.

The resulting files are small (~1-2 MB) and let the server start instantly and
run out-of-the-box without the 148 MB raw dataset.

Run:  python -m web.prepare_demo
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import train_test_split

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.preprocess import Preprocessor      # noqa: E402
from src.models.baseline import SklearnModel      # noqa: E402

SEED = 42
TEST_SIZE = 0.20
N_LEGIT_SAMPLE = 3000          # held-out legit rows to keep for the feed
OUT_DIR = Path(__file__).resolve().parent
ART = REPO_ROOT / "artifacts"


def max_f1_threshold(y: np.ndarray, scores: np.ndarray) -> float:
    p, r, thr = precision_recall_curve(y, scores)
    f1 = 2 * p * r / np.clip(p + r, 1e-9, None)
    return float(thr[int(np.argmax(f1[:-1]))]) if len(thr) else 0.5


def main() -> None:
    raw = REPO_ROOT / "data" / "creditcard.csv"
    sample = REPO_ROOT / "data" / "sample_transactions.csv"
    src = raw if raw.exists() else sample
    print(f"[prep] loading {src}")
    df = pd.read_csv(src)
    y = df["Class"].astype(int).to_numpy()
    X = df.drop(columns=["Class"])

    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED, stratify=y
    )
    print(f"[prep] held-out test: {len(X_test):,} rows, {int(y_test.sum())} fraud")

    pre = Preprocessor.load(ART / "preprocessor.joblib")
    Xtmp_p = pre.transform(X_tmp)

    # load models and pick thresholds on the NON-test portion
    models: dict[str, object] = {"rf": SklearnModel.load(ART / "random_forest.joblib")}
    try:
        from src.models.mlp import MLP
        models["mlp"] = MLP.load(ART / "mlp.pt")
    except Exception as exc:
        print(f"[prep] MLP unavailable: {exc}")

    thresholds = {}
    for name, m in models.items():
        thresholds[name] = round(max_f1_threshold(y_tmp, m.predict_proba(Xtmp_p)), 6)
    print(f"[prep] thresholds (max-F1 on non-test): {thresholds}")

    # compact feed: all held-out frauds + a random slice of held-out legit
    X_test = X_test.reset_index(drop=True)
    y_test = np.asarray(y_test)
    fraud_pos = np.where(y_test == 1)[0]
    legit_pos = np.where(y_test == 0)[0]
    rng = np.random.default_rng(SEED)
    legit_keep = rng.choice(legit_pos, size=min(N_LEGIT_SAMPLE, len(legit_pos)), replace=False)
    keep = np.sort(np.concatenate([fraud_pos, legit_keep]))

    demo = X_test.iloc[keep].copy()
    demo["Class"] = y_test[keep]
    demo = demo.sample(frac=1.0, random_state=SEED).reset_index(drop=True)  # shuffle
    out_csv = OUT_DIR / "demo_data.csv"
    demo.to_csv(out_csv, index=False)

    meta = {
        "thresholds": thresholds,
        "source": src.name,
        "test_rows_total": int(len(X_test)),
        "test_fraud_total": int(y_test.sum()),
        "demo_rows": int(len(demo)),
        "demo_fraud": int(demo["Class"].sum()),
        "seed": SEED,
        "test_size": TEST_SIZE,
    }
    (OUT_DIR / "demo_meta.json").write_text(json.dumps(meta, indent=2))
    size_mb = out_csv.stat().st_size / 1e6
    print(f"[prep] wrote {out_csv.name} ({len(demo):,} rows, {size_mb:.2f} MB) "
          f"and demo_meta.json")


if __name__ == "__main__":
    main()
