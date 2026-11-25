"""Data-drift monitoring via the Population Stability Index (PSI).

A deployed fraud model silently degrades when the live transaction distribution
drifts away from the data it was trained on. PSI is the industry-standard measure
of that shift, feature by feature.

Interpretation (standard banking convention):

    PSI < 0.10          -> stable        (no action)
    0.10 <= PSI < 0.25  -> moderate shift (warn / investigate)
    PSI >= 0.25         -> significant shift (alert / consider retraining)

CLI: ``python -m monitoring.drift_monitor``
Builds a reference distribution from the training split and compares it against
(a) the held-out test split and (b) an intentionally drifted copy, to demonstrate
the monitor firing. Writes ``outputs/drift_report.json``.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.data.preprocess import load_dataframe
from src.utils.common import ensure_dir, load_config, resolve, set_seed

_EPS = 1e-6  # guards against empty bins / log(0)


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index between a reference and a current 1-D sample.

    Bin edges are quantiles of the *reference* distribution, so each reference bin
    holds ~the same mass. Empty bins are floored with a small epsilon to keep the
    logarithm finite.

        PSI = sum_i (cur_frac_i - ref_frac_i) * ln(cur_frac_i / ref_frac_i)
    """
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    if reference.size == 0 or current.size == 0:
        return 0.0

    # Quantile edges from the reference; dedupe to avoid zero-width bins.
    quantiles = np.linspace(0, 1, bins + 1)
    edges = np.unique(np.quantile(reference, quantiles))
    if edges.size < 2:  # reference is constant -> no meaningful bins
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf  # open-ended tails

    ref_counts, _ = np.histogram(reference, bins=edges)
    cur_counts, _ = np.histogram(current, bins=edges)

    ref_frac = ref_counts / ref_counts.sum()
    cur_frac = cur_counts / cur_counts.sum()
    ref_frac = np.clip(ref_frac, _EPS, None)
    cur_frac = np.clip(cur_frac, _EPS, None)

    return float(np.sum((cur_frac - ref_frac) * np.log(cur_frac / ref_frac)))


def classify_drift(psi_value: float, warn: float = 0.10, alert: float = 0.25) -> str:
    """Map a PSI value to 'stable' / 'warn' / 'alert'."""
    if psi_value >= alert:
        return "alert"
    if psi_value >= warn:
        return "warn"
    return "stable"


def compute_feature_psi(
    ref_df: pd.DataFrame,
    cur_df: pd.DataFrame,
    feature_names: list[str],
    bins: int = 10,
) -> dict:
    """Per-feature PSI plus overall max/mean summary.

    Returns a dict:
        {"per_feature": {feat: psi}, "max": float, "mean": float,
         "worst_feature": str}
    """
    per_feature = {
        f: psi(ref_df[f].to_numpy(), cur_df[f].to_numpy(), bins=bins)
        for f in feature_names
        if f in ref_df.columns and f in cur_df.columns
    }
    if not per_feature:
        return {"per_feature": {}, "max": 0.0, "mean": 0.0, "worst_feature": None}
    worst = max(per_feature, key=per_feature.get)
    values = np.array(list(per_feature.values()))
    return {
        "per_feature": per_feature,
        "max": float(values.max()),
        "mean": float(values.mean()),
        "worst_feature": worst,
    }


def _inject_drift(df: pd.DataFrame, seed: int = 7) -> pd.DataFrame:
    """Return a copy with deliberate covariate shift to demonstrate the monitor."""
    rng = np.random.default_rng(seed)
    drifted = df.copy()
    # Simulate inflation + behaviour change in production traffic.
    drifted["Amount"] = drifted["Amount"] * 1.8 + rng.normal(5, 2, len(drifted))
    for col in ("V4", "V10", "V14"):
        if col in drifted.columns:
            drifted[col] = drifted[col] + 1.5
    return drifted


def _report(title: str, summary: dict, warn: float, alert: float) -> dict:
    """Print a sorted per-feature table and return a serialisable section."""
    print(f"\n=== Drift report: {title} ===")
    print(f"{'feature':<10}{'PSI':>10}  status")
    rows = sorted(summary["per_feature"].items(), key=lambda kv: kv[1], reverse=True)
    for feat, value in rows:
        print(f"{feat:<10}{value:>10.4f}  {classify_drift(value, warn, alert)}")
    overall = classify_drift(summary["max"], warn, alert)
    print(f"-> overall: max PSI={summary['max']:.4f} on '{summary['worst_feature']}'"
          f"  mean={summary['mean']:.4f}  status={overall.upper()}")
    return {
        "per_feature": summary["per_feature"],
        "max_psi": summary["max"],
        "mean_psi": summary["mean"],
        "worst_feature": summary["worst_feature"],
        "overall_status": overall,
    }


def main() -> None:
    cfg = load_config()
    set_seed(cfg.get("seed", 42))
    warn = cfg["monitoring"]["psi_warn"]
    alert = cfg["monitoring"]["psi_alert"]

    df = load_dataframe(cfg)
    target = cfg["data"]["target_column"]
    features = [c for c in df.columns if c != target]

    # Reference = a sample of the data the model "trained on"; current = fresh draw.
    ref = df.sample(frac=0.5, random_state=cfg.get("seed", 42))
    current = df.drop(index=ref.index)
    drifted = _inject_drift(current, seed=cfg.get("seed", 42))

    stable_summary = compute_feature_psi(ref, current, features)
    drift_summary = compute_feature_psi(ref, drifted, features)

    report = {
        "thresholds": {"warn": warn, "alert": alert},
        "stable_vs_reference": _report("current traffic (expected: stable)",
                                       stable_summary, warn, alert),
        "drifted_vs_reference": _report("drifted traffic (expected: alert)",
                                        drift_summary, warn, alert),
    }

    out = ensure_dir(resolve(cfg["paths"]["outputs"])) / "drift_report.json"
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print(f"\n[monitor] wrote {out}")


if __name__ == "__main__":
    main()
