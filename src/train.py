"""Training entry point for every model in the project.

Usage
-----
    python -m src.train --model all          # baselines + MLP + autoencoder
    python -m src.train --model mlp --epochs 60
    python -m src.train --model autoencoder

Artifacts are written to ``artifacts/`` (models + preprocessor) and training
histories to ``outputs/`` so that ``evaluate.py`` can draw learning curves.
"""
from __future__ import annotations

import argparse
import copy
import json
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.data.preprocess import prepare_data
from src.models.autoencoder import build_autoencoder
from src.models.baseline import BASELINES
from src.models.losses import build_loss
from src.models.mlp import build_mlp
from src.utils.common import ensure_dir, get_device, load_config, resolve, set_seed
from src.utils.metrics import pr_auc, select_threshold


# --------------------------------------------------------------------------- #
# Baselines
# --------------------------------------------------------------------------- #
def train_baseline(key: str, splits, cfg: dict) -> dict:
    model = BASELINES[key](seed=cfg.get("seed", 42))
    t0 = time.time()
    model.fit(splits.X_train, splits.y_train)
    val_scores = model.predict_proba(splits.X_val)
    val_ap = pr_auc(splits.y_val, val_scores)
    art = resolve(cfg["paths"]["artifacts"]) / f"{model.name}.joblib"
    model.save(art)
    print(f"[train] {model.name}: val PR-AUC={val_ap:.4f}  ({time.time()-t0:.1f}s) -> {art.name}")
    return {"model": model.name, "val_pr_auc": val_ap}


# --------------------------------------------------------------------------- #
# MLP (supervised)
# --------------------------------------------------------------------------- #
def train_mlp(splits, cfg: dict) -> dict:
    device = get_device()
    set_seed(cfg.get("seed", 42))
    model = build_mlp(splits.n_features, cfg)
    loss_fn = build_loss(cfg, pos_weight_value=splits.pos_weight, device=device)

    opt = torch.optim.Adam(
        model.parameters(), lr=cfg["mlp"]["lr"],
        weight_decay=cfg["mlp"]["weight_decay"],
    )

    Xtr = torch.as_tensor(splits.X_train, dtype=torch.float32)
    ytr = torch.as_tensor(splits.y_train, dtype=torch.float32).view(-1, 1)
    loader = DataLoader(TensorDataset(Xtr, ytr),
                        batch_size=cfg["mlp"]["batch_size"], shuffle=True)

    history = {"train_loss": [], "val_pr_auc": []}
    best_ap, best_state, patience = -1.0, None, 0
    max_patience = cfg["mlp"]["early_stopping_patience"]

    for epoch in range(1, cfg["mlp"]["epochs"] + 1):
        model.train()
        epoch_loss = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            epoch_loss += loss.item() * len(xb)
        epoch_loss /= len(loader.dataset)

        val_ap = pr_auc(splits.y_val, model.predict_proba(splits.X_val))
        history["train_loss"].append(epoch_loss)
        history["val_pr_auc"].append(val_ap)

        if val_ap > best_ap:
            best_ap, best_state, patience = val_ap, copy.deepcopy(model.state_dict()), 0
        else:
            patience += 1
        if epoch % 5 == 0 or epoch == 1:
            print(f"[train] mlp epoch {epoch:3d}  loss={epoch_loss:.4f}  val PR-AUC={val_ap:.4f}")
        if patience >= max_patience:
            print(f"[train] mlp early stop at epoch {epoch} (best val PR-AUC={best_ap:.4f})")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    art = resolve(cfg["paths"]["artifacts"]) / "mlp.pt"
    model.save(art)

    # Choose and store the operating threshold on validation (never on test).
    thr = select_threshold(
        splits.y_val, model.predict_proba(splits.X_val),
        strategy=cfg["evaluate"]["threshold_strategy"],
        min_precision=cfg["evaluate"]["min_precision"],
    )
    _save_history("mlp", history, extra={"threshold": thr, "best_val_pr_auc": best_ap})
    print(f"[train] mlp: best val PR-AUC={best_ap:.4f}  threshold={thr:.4f} -> {art.name}")
    return {"model": "mlp", "val_pr_auc": best_ap, "threshold": thr}


# --------------------------------------------------------------------------- #
# Autoencoder (unsupervised, trained on legit only)
# --------------------------------------------------------------------------- #
def train_autoencoder(splits, cfg: dict) -> dict:
    device = get_device()
    set_seed(cfg.get("seed", 42))
    model = build_autoencoder(splits.n_features, cfg)

    # Train only on legitimate transactions.
    normal_mask = splits.y_train == 0
    Xn = torch.as_tensor(splits.X_train[normal_mask], dtype=torch.float32)
    loader = DataLoader(TensorDataset(Xn),
                        batch_size=cfg["autoencoder"]["batch_size"], shuffle=True)

    opt = torch.optim.Adam(model.parameters(), lr=cfg["autoencoder"]["lr"])
    mse = torch.nn.MSELoss()

    val_normal = splits.X_val[splits.y_val == 0]
    history = {"train_loss": [], "val_recon": []}
    best_val, best_state, patience = float("inf"), None, 0
    max_patience = cfg["autoencoder"]["early_stopping_patience"]

    for epoch in range(1, cfg["autoencoder"]["epochs"] + 1):
        model.train()
        epoch_loss = 0.0
        for (xb,) in loader:
            xb = xb.to(device)
            opt.zero_grad()
            loss = mse(model(xb), xb)
            loss.backward()
            opt.step()
            epoch_loss += loss.item() * len(xb)
        epoch_loss /= len(loader.dataset)

        val_recon = float(model.reconstruction_error(val_normal).mean())
        history["train_loss"].append(epoch_loss)
        history["val_recon"].append(val_recon)

        if val_recon < best_val:
            best_val, best_state, patience = val_recon, copy.deepcopy(model.state_dict()), 0
        else:
            patience += 1
        if epoch % 5 == 0 or epoch == 1:
            print(f"[train] ae epoch {epoch:3d}  loss={epoch_loss:.5f}  val recon={val_recon:.5f}")
        if patience >= max_patience:
            print(f"[train] ae early stop at epoch {epoch}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    # Calibrate the anomaly score on normal training errors, then pick threshold.
    normal_errors = model.reconstruction_error(splits.X_train[normal_mask])
    model.calibrate(normal_errors, percentile=99.0)
    art = resolve(cfg["paths"]["artifacts"]) / "autoencoder.pt"
    model.save(art)

    val_ap = pr_auc(splits.y_val, model.predict_proba(splits.X_val))
    thr = select_threshold(splits.y_val, model.predict_proba(splits.X_val),
                           strategy="max_f1")
    _save_history("autoencoder", history, extra={"threshold": thr, "val_pr_auc": val_ap})
    print(f"[train] autoencoder: val PR-AUC={val_ap:.4f}  threshold={thr:.4f} -> {art.name}")
    return {"model": "autoencoder", "val_pr_auc": val_ap, "threshold": thr}


# --------------------------------------------------------------------------- #
def _save_history(name: str, history: dict, extra: dict | None = None) -> None:
    out = resolve(load_config()["paths"]["outputs"])
    ensure_dir(out)
    payload = {"history": history, **(extra or {})}
    with open(out / f"history_{name}.json", "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train fraud-detection models.")
    parser.add_argument("--model", default="all",
                        choices=["all", "logreg", "rf", "mlp", "autoencoder"])
    parser.add_argument("--config", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.epochs:
        cfg["mlp"]["epochs"] = args.epochs
        cfg["autoencoder"]["epochs"] = args.epochs
    set_seed(cfg.get("seed", 42))

    splits = prepare_data(cfg)
    # Persist the fitted preprocessor for the demo / inference.
    splits.preprocessor.save(resolve(cfg["paths"]["artifacts"]) / "preprocessor.joblib")

    results = []
    want = args.model
    if want in ("all", "logreg"):
        results.append(train_baseline("logreg", splits, cfg))
    if want in ("all", "rf"):
        results.append(train_baseline("rf", splits, cfg))
    if want in ("all", "mlp"):
        results.append(train_mlp(splits, cfg))
    if want in ("all", "autoencoder"):
        results.append(train_autoencoder(splits, cfg))

    print("\n=== training summary (validation) ===")
    for r in results:
        print(f"  {r['model']:<16} val PR-AUC = {r['val_pr_auc']:.4f}")


if __name__ == "__main__":
    main()
