"""Evaluation entry point: test-set metrics, baseline comparison, plots, examples.

Loads every model artifact that exists, scores the held-out TEST split, and
reports PR-AUC-centred metrics for each. Operating thresholds come from the values
chosen on validation during training (never tuned on test). Produces:

    outputs/metrics.json        - full metric table for every model
    outputs/examples.json       - example correct/failure predictions (best model)
    reports/figures/*.png       - PR curves, ROC curves, learning curves, confusion

Usage:  python -m src.evaluate
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.data.preprocess import prepare_data
from src.models.autoencoder import AutoEncoder
from src.models.baseline import SklearnModel
from src.models.mlp import MLP
from src.utils.calibration import apply_calibrator, brier, fit_calibrator, reliability_curve
from src.utils.common import ensure_dir, load_config, resolve, set_seed
from src.utils.metrics import compute_metrics, select_threshold
from src.utils import plots

# model key -> (artifact filename, loader)
_ARTIFACTS = {
    "logistic_regression": "logistic_regression.joblib",
    "random_forest": "random_forest.joblib",
    "mlp": "mlp.pt",
    "autoencoder": "autoencoder.pt",
}


def _load_models(cfg: dict) -> dict:
    art = resolve(cfg["paths"]["artifacts"])
    models = {}
    for name, fname in _ARTIFACTS.items():
        path = art / fname
        if not path.exists():
            continue
        if name in ("logistic_regression", "random_forest"):
            models[name] = SklearnModel.load(path)
        elif name == "mlp":
            models[name] = MLP.load(path, hidden_dims=cfg["mlp"]["hidden_dims"],
                                    dropout=cfg["mlp"]["dropout"])
        elif name == "autoencoder":
            models[name] = AutoEncoder.load(path,
                                            hidden_dims=cfg["autoencoder"]["hidden_dims"])
    return models


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained fraud models.")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.get("seed", 42))
    splits = prepare_data(cfg)  # same seed -> same test split as training

    models = _load_models(cfg)
    if not models:
        print("No trained artifacts found. Run `python -m src.train --model all` first.")
        return

    results: dict[str, dict] = {}
    test_scores_by_model: dict[str, np.ndarray] = {}
    test_raw_by_model: dict[str, np.ndarray] = {}
    reliability: dict[str, tuple] = {}

    for name, model in models.items():
        val_raw = model.predict_proba(splits.X_val)
        test_raw = model.predict_proba(splits.X_test)

        # Calibrate on validation (isotonic, monotone -> preserves ranking), then
        # apply to test. The threshold is chosen on the CALIBRATED validation
        # scores, which keeps it in a meaningful probability range.
        cal = fit_calibrator(val_raw, splits.y_val, method="isotonic")
        val_scores = apply_calibrator(cal, val_raw)
        test_scores = apply_calibrator(cal, test_raw)

        thr = select_threshold(
            splits.y_val, val_scores,
            strategy=cfg["evaluate"]["threshold_strategy"],
            min_precision=cfg["evaluate"]["min_precision"],
        )
        m = compute_metrics(splits.y_test, test_scores, thr)
        d = m.to_dict()
        d["brier_raw"] = brier(splits.y_test, test_raw)
        d["brier_calibrated"] = brier(splits.y_test, test_scores)
        results[name] = d
        test_scores_by_model[name] = test_scores
        test_raw_by_model[name] = test_raw
        centres, obs, _ = reliability_curve(splits.y_test, test_scores)
        reliability[name] = (centres, obs)
        print(f"[eval] {name:<20} {m.summary()}  "
              f"Brier {d['brier_raw']:.4f}->{d['brier_calibrated']:.4f}")

    # --- persist metrics --------------------------------------------------- #
    out = ensure_dir(resolve(cfg["paths"]["outputs"]))
    with open(out / "metrics.json", "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)

    # --- comparison table (markdown) --------------------------------------- #
    print("\n=== TEST-SET COMPARISON (sorted by PR-AUC) ===")
    header = f"{'model':<20} {'PR-AUC':>8} {'ROC-AUC':>8} {'Prec':>7} {'Recall':>7} {'F1':>7}"
    print(header); print("-" * len(header))
    for name, m in sorted(results.items(), key=lambda kv: kv[1]["pr_auc"], reverse=True):
        print(f"{name:<20} {m['pr_auc']:>8.4f} {m['roc_auc']:>8.4f} "
              f"{m['precision']:>7.3f} {m['recall']:>7.3f} {m['f1']:>7.3f}")

    # --- plots ------------------------------------------------------------- #
    fig_dir = cfg["paths"]["figures"]
    plots.plot_pr_curves(test_scores_by_model, splits.y_test, f"{fig_dir}/pr_curves.png")
    plots.plot_roc_curves(test_scores_by_model, splits.y_test, f"{fig_dir}/roc_curves.png")

    # Reliability diagram: all models calibrated, plus the best model's RAW curve
    # so the calibration improvement is visible.
    best_for_rel = max(results, key=lambda k: results[k]["pr_auc"])
    rel_centres, rel_obs, _ = reliability_curve(splits.y_test, test_raw_by_model[best_for_rel])
    rel_plot = {f"{best_for_rel} (raw)": (rel_centres, rel_obs)}
    for nm, curve in reliability.items():
        rel_plot[f"{nm} (cal.)"] = curve
    plots.plot_reliability(rel_plot, f"{fig_dir}/reliability.png")

    for name in ("mlp", "autoencoder"):
        hist_path = out / f"history_{name}.json"
        if hist_path.exists():
            with open(hist_path, encoding="utf-8") as fh:
                hist = json.load(fh)["history"]
            plots.plot_learning_curve(hist, name, f"{fig_dir}/learning_curve_{name}.png")

    # Best model -> confusion matrix + example predictions.
    best = max(results, key=lambda k: results[k]["pr_auc"])
    best_thr = results[best]["threshold"]
    best_scores = test_scores_by_model[best]
    y_pred = (best_scores >= best_thr).astype(int)
    plots.plot_confusion(splits.y_test, y_pred, best, f"{fig_dir}/confusion_{best}.png")

    _write_examples(best, splits, best_scores, best_thr, out)
    print(f"\n[eval] best model by PR-AUC: {best}")
    print(f"[eval] figures -> {resolve(fig_dir)}")
    print(f"[eval] metrics -> {out / 'metrics.json'}")


def _write_examples(best, splits, scores, thr, out: Path) -> None:
    """Save >=3 example predictions incl. failure cases (FN and FP)."""
    y = splits.y_test
    pred = (scores >= thr).astype(int)
    fn_idx = np.where((y == 1) & (pred == 0))[0][:3]   # missed frauds
    fp_idx = np.where((y == 0) & (pred == 1))[0][:3]   # false alarms
    tp_idx = np.where((y == 1) & (pred == 1))[0][:3]   # caught frauds

    def pack(idxs, kind):
        return [{"kind": kind, "index": int(i), "true": int(y[i]),
                 "score": round(float(scores[i]), 4), "pred": int(pred[i])}
                for i in idxs]

    examples = {"model": best, "threshold": round(float(thr), 4),
                "caught_fraud": pack(tp_idx, "true_positive"),
                "missed_fraud": pack(fn_idx, "false_negative"),
                "false_alarm": pack(fp_idx, "false_positive")}
    with open(out / "examples.json", "w", encoding="utf-8") as fh:
        json.dump(examples, fh, indent=2)
    print(f"[eval] example predictions (incl. failure cases) -> {out / 'examples.json'}")


if __name__ == "__main__":
    main()
