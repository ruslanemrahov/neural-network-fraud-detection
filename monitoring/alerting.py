"""Scoring and alert generation for a stream of scored transactions.

Turns model risk scores into actionable, severity-ranked alerts for an analyst
queue. Two severities:

    high   -> score >= alert_score_threshold (config)   : review first
    medium -> threshold <= score < alert_score_threshold : review when capacity allows

CLI: ``python -m monitoring.alerting``
Loads a trained model (MLP preferred, Random Forest fallback), scores the test
split, emits alerts and writes ``outputs/alerts.json``. Exits cleanly with a hint
if no model has been trained yet.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import numpy as np

from src.data.preprocess import prepare_data
from src.utils.common import ensure_dir, load_config, resolve, set_seed


@dataclass
class Alert:
    transaction_index: int
    score: float
    severity: str   # "high" | "medium"
    reason: str


class AlertManager:
    """Generates and summarises alerts from model risk scores."""

    def __init__(self, threshold: float = 0.5, high_threshold: float = 0.80):
        self.threshold = float(threshold)
        self.high_threshold = float(high_threshold)

    def score_batch(self, model, X: np.ndarray) -> np.ndarray:
        """Return P(fraud) for a feature matrix via the shared predict_proba API."""
        return np.asarray(model.predict_proba(X), dtype=float)

    def generate_alerts(self, scores: np.ndarray) -> list[Alert]:
        """Create severity-ranked alerts for scores at/above the medium threshold."""
        scores = np.asarray(scores, dtype=float)
        alerts: list[Alert] = []
        for idx in np.where(scores >= self.threshold)[0]:
            s = float(scores[idx])
            if s >= self.high_threshold:
                sev, reason = "high", f"score {s:.3f} >= high threshold {self.high_threshold:.2f}"
            else:
                sev, reason = "medium", f"score {s:.3f} >= review threshold {self.threshold:.2f}"
            alerts.append(Alert(int(idx), s, sev, reason))
        # Highest risk first — this is the analyst's work queue order.
        alerts.sort(key=lambda a: a.score, reverse=True)
        return alerts

    @staticmethod
    def summarise(alerts: list[Alert], n_total: int) -> dict:
        high = sum(a.severity == "high" for a in alerts)
        medium = sum(a.severity == "medium" for a in alerts)
        return {
            "n_transactions": int(n_total),
            "n_alerts": len(alerts),
            "n_high": high,
            "n_medium": medium,
            "alert_rate": (len(alerts) / n_total) if n_total else 0.0,
        }


def _load_model(cfg: dict):
    """Prefer the MLP; fall back to the Random Forest baseline. None if neither."""
    art = resolve(cfg["paths"]["artifacts"])
    mlp_path = art / "mlp.pt"
    rf_path = art / "random_forest.joblib"
    if mlp_path.exists():
        from src.models.mlp import MLP
        model = MLP.load(mlp_path, hidden_dims=cfg["mlp"]["hidden_dims"],
                         dropout=cfg["mlp"]["dropout"])
        return model, "mlp"
    if rf_path.exists():
        from src.models.baseline import SklearnModel
        return SklearnModel.load(rf_path), "random_forest"
    return None, None


def _load_threshold(cfg: dict, default: float = 0.5) -> float:
    hist = resolve(cfg["paths"]["outputs"]) / "history_mlp.json"
    if hist.exists():
        try:
            with open(hist, encoding="utf-8") as fh:
                return float(json.load(fh).get("threshold", default))
        except (ValueError, KeyError, json.JSONDecodeError):
            pass
    return default


def main() -> None:
    cfg = load_config()
    set_seed(cfg.get("seed", 42))

    model, name = _load_model(cfg)
    if model is None:
        print("[alerting] No trained model found in artifacts/. "
              "Train one first: `python -m src.train --model mlp` (or rf).")
        raise SystemExit(0)

    splits = prepare_data(cfg)
    threshold = _load_threshold(cfg)
    mgr = AlertManager(threshold=threshold,
                       high_threshold=cfg["monitoring"]["alert_score_threshold"])

    scores = mgr.score_batch(model, splits.X_test)
    alerts = mgr.generate_alerts(scores)
    summary = mgr.summarise(alerts, len(scores))

    # How many of the raised alerts are truly fraud (precision of the queue)?
    y_test = np.asarray(splits.y_test).astype(int)
    flagged = np.array([a.transaction_index for a in alerts], dtype=int)
    true_fraud_in_queue = int(y_test[flagged].sum()) if flagged.size else 0
    summary["true_fraud_in_queue"] = true_fraud_in_queue
    summary["queue_precision"] = (true_fraud_in_queue / len(alerts)) if alerts else 0.0

    print(f"[alerting] model={name}  threshold={threshold:.3f}  "
          f"high>={cfg['monitoring']['alert_score_threshold']:.2f}")
    print(f"[alerting] {summary['n_alerts']} alerts "
          f"({summary['n_high']} high, {summary['n_medium']} medium) "
          f"from {summary['n_transactions']} tx | alert rate {summary['alert_rate']:.3%}")
    print(f"[alerting] queue precision = {summary['queue_precision']:.3f} "
          f"({true_fraud_in_queue} real frauds among the alerts)")

    out = ensure_dir(resolve(cfg["paths"]["outputs"])) / "alerts.json"
    payload = {
        "model": name,
        "summary": summary,
        "top_alerts": [asdict(a) for a in alerts[:50]],  # cap the dump
    }
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    print(f"[alerting] wrote {out}")


if __name__ == "__main__":
    main()
