"""Real-time fraud-detection demo server (FastAPI).

Serves a small, soft-looking web UI that streams REAL transactions from the
dataset and scores each one with the project's REAL trained models
(neural-network MLP + Random Forest). Nothing is simulated: every probability
shown comes from `model.predict_proba` on a genuine, leakage-safe preprocessed
transaction.

Run:
    python -m web.server
    # or: uvicorn web.server:app --host 0.0.0.0 --port 8000
Then open http://localhost:8000
"""
from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

# --- make the repo importable no matter where uvicorn is launched from ------
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from fastapi import FastAPI, Query                       # noqa: E402
from fastapi.responses import FileResponse, JSONResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles              # noqa: E402
from sklearn.metrics import precision_recall_curve       # noqa: E402
from sklearn.model_selection import train_test_split     # noqa: E402

from src.data.preprocess import Preprocessor            # noqa: E402
from src.models.baseline import SklearnModel            # noqa: E402

SEED = 42
TEST_SIZE = 0.20

HERE = Path(__file__).resolve().parent
STATIC_DIR = HERE / "static"
ART = REPO_ROOT / "artifacts"

# Features we surface to the UI as the "why" behind a decision. EDA showed these
# separate fraud from legit most strongly, so they make the demo legible.
KEY_FEATURES = ["V14", "V10", "V4", "V12", "V17"]
# Share of the live feed that is drawn from the (rare) fraud pool, purely so the
# demo shows the model catching fraud often enough to watch. Every transaction
# is still a REAL row scored by the REAL model; only the *order* is paced.
DEMO_FRAUD_MIX = 0.12


class Engine:
    """Loads models + data once and scores single transactions on demand."""

    def __init__(self) -> None:
        self.pre: Preprocessor = Preprocessor.load(ART / "preprocessor.joblib")
        self.feat = self.pre.feature_names_
        self.models: dict[str, object] = {}
        self.kind: dict[str, str] = {}

        # Random Forest (best PR-AUC) -------------------------------------
        rf = SklearnModel.load(ART / "random_forest.joblib")
        try:
            rf.estimator.n_jobs = 1  # single-row inference: avoid parallel fork
        except Exception:
            pass
        self.models["rf"] = rf
        self.kind["rf"] = "Random Forest"

        # Neural network (MLP) — the star of a neural-networks course ------
        try:
            from src.models.mlp import MLP
            self.models["mlp"] = MLP.load(ART / "mlp.pt")
            self.kind["mlp"] = "Neural Network (MLP)"
        except Exception as exc:  # torch missing / ckpt issue -> RF-only demo
            print(f"[warn] MLP unavailable, RF-only: {exc}")

        # Data + thresholds. Fast path: the pre-baked demo cache (built by
        # web/prepare_demo.py) — a compact slice of HELD-OUT test transactions
        # plus the operating thresholds. This keeps startup instant and needs no
        # heavy scoring. Fallback: rebuild the split from the raw dataset.
        cache_csv = HERE / "demo_data.csv"
        cache_meta = HERE / "demo_meta.json"
        self.threshold: dict[str, float] = {}

        if cache_csv.exists() and cache_meta.exists():
            df = pd.read_csv(cache_csv)
            meta = json.loads(cache_meta.read_text())
            self.threshold = {k: float(v) for k, v in meta["thresholds"].items()}
            self.source = meta.get("source", cache_csv.name) + " (held-out test)"
        else:
            df, self.threshold = self._rebuild_from_raw()

        self.y = df["Class"].astype(int).to_numpy()
        self.X = df.drop(columns=["Class"]).reset_index(drop=True)
        self.Xp = self.pre.transform(self.X)
        self.fraud_idx = np.where(self.y == 1)[0].tolist()
        self.legit_idx = np.where(self.y == 0)[0].tolist()

        # If a model has no cached threshold (e.g. rebuilt without it), default.
        for name in self.models:
            self.threshold.setdefault(name, 0.5)
        print(f"[engine] {self.source}: streaming {len(self.X):,} held-out rows, "
              f"{len(self.fraud_idx)} fraud; thresholds={self.threshold}")

    def _rebuild_from_raw(self) -> tuple[pd.DataFrame, dict]:
        """Fallback: reproduce the seed-42 test split from the raw dataset."""
        raw = REPO_ROOT / "data" / "creditcard.csv"
        sample = REPO_ROOT / "data" / "sample_transactions.csv"
        src = raw if raw.exists() else sample
        self.source = src.name + " (rebuilt test split)"
        df = pd.read_csv(src)
        y = df["Class"].astype(int).to_numpy()
        X = df.drop(columns=["Class"])
        X_tmp, X_test, y_tmp, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=SEED, stratify=y,
        )
        Xtmp_p = self.pre.transform(X_tmp)
        thr = {n: self._max_f1_threshold(y_tmp, m.predict_proba(Xtmp_p))
               for n, m in self.models.items()}
        out = X_test.copy()
        out["Class"] = y_test
        return out.reset_index(drop=True), thr

    @staticmethod
    def _max_f1_threshold(y: np.ndarray, scores: np.ndarray) -> float:
        p, r, thr = precision_recall_curve(y, scores)
        f1 = 2 * p * r / np.clip(p + r, 1e-9, None)
        if len(thr) == 0:
            return 0.5
        return float(thr[int(np.argmax(f1[:-1]))])

    def pick_index(self, force: str | None) -> int:
        if force == "fraud" and self.fraud_idx:
            return random.choice(self.fraud_idx)
        if force == "legit" and self.legit_idx:
            return random.choice(self.legit_idx)
        if random.random() < DEMO_FRAUD_MIX and self.fraud_idx:
            return random.choice(self.fraud_idx)
        return random.choice(self.legit_idx)

    def score(self, model_name: str, force: str | None = None) -> dict:
        name = model_name if model_name in self.models else next(iter(self.models))
        model = self.models[name]
        idx = self.pick_index(force)

        row = self.Xp[idx:idx + 1]
        t0 = time.perf_counter()
        prob = float(model.predict_proba(row)[0])
        latency = (time.perf_counter() - t0) * 1000.0

        thr = self.threshold[name]
        decision = "fraud" if prob >= thr else "legit"
        actual = int(self.y[idx])
        raw = self.X.iloc[idx]
        return {
            "id": int(idx),
            "amount": round(float(raw.get("Amount", 0.0)), 2),
            "features": {f: round(float(raw[f]), 2) for f in KEY_FEATURES if f in raw},
            "probability": round(prob, 4),
            "threshold": round(thr, 4),
            "decision": decision,
            "actual": actual,
            "correct": int((decision == "fraud") == bool(actual)),
            "latency_ms": round(latency, 2),
            "model": name,
            "model_label": self.kind[name],
        }

    def meta(self) -> dict:
        return {
            "models": [{"id": k, "label": v} for k, v in self.kind.items()],
            "default_model": "mlp" if "mlp" in self.models else "rf",
            "thresholds": {k: round(v, 4) for k, v in self.threshold.items()},
            "n_features": len(self.feat),
            "key_features": KEY_FEATURES,
            "dataset": self.source,
            "n_rows": int(len(self.X)),
            "n_fraud": int(len(self.fraud_idx)),
            "fraud_rate": round(len(self.fraud_idx) / max(len(self.X), 1), 5),
        }


app = FastAPI(title="Real-Time Fraud Detection AI")
engine: Engine | None = None


@app.on_event("startup")
def _load() -> None:
    global engine
    engine = Engine()


@app.get("/api/meta")
def api_meta() -> JSONResponse:
    return JSONResponse(engine.meta())


@app.get("/api/transaction")
def api_transaction(
    model: str = Query("mlp"),
    force: str | None = Query(None, pattern="^(fraud|legit)$"),
) -> JSONResponse:
    return JSONResponse(engine.score(model, force))


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/", StaticFiles(directory=str(STATIC_DIR)), name="static")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("web.server:app", host="0.0.0.0", port=8000, reload=False)
