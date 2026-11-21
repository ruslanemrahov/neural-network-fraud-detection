"""Supervised MLP classifier for fraud detection (PyTorch).

Architecture (configurable via ``config.yaml``):

    input(n_features) -> [Linear -> BatchNorm -> ReLU -> Dropout] * k -> Linear(1)

The network outputs a single **logit**; we keep the sigmoid outside the module so
training can use the numerically stable ``BCEWithLogitsLoss`` (and its
``pos_weight`` for the imbalance). ``predict_proba`` applies the sigmoid for
inference and returns P(fraud).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from src.utils.common import ensure_dir, get_device, resolve


class MLP(nn.Module):
    def __init__(
        self,
        n_features: int,
        hidden_dims: list[int] | None = None,
        dropout: float = 0.3,
    ):
        super().__init__()
        hidden_dims = hidden_dims or [64, 32, 16]
        layers: list[nn.Module] = []
        prev = n_features
        for h in hidden_dims:
            layers += [
                nn.Linear(prev, h),
                nn.BatchNorm1d(h),
                nn.ReLU(),
                nn.Dropout(dropout),
            ]
            prev = h
        layers.append(nn.Linear(prev, 1))  # single logit
        self.net = nn.Sequential(*layers)
        self.n_features = n_features
        self.name = "mlp"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    # --- inference helpers ------------------------------------------------- #
    @torch.no_grad()
    def predict_proba(self, X: np.ndarray, batch_size: int = 8192) -> np.ndarray:
        """Return P(fraud) for a feature matrix as a 1-D numpy array."""
        self.eval()
        device = next(self.parameters()).device
        X_t = torch.as_tensor(np.asarray(X), dtype=torch.float32)
        out = []
        for i in range(0, len(X_t), batch_size):
            batch = X_t[i:i + batch_size].to(device)
            out.append(torch.sigmoid(self(batch)).cpu().numpy().ravel())
        return np.concatenate(out) if out else np.array([])

    # --- persistence ------------------------------------------------------- #
    def save(self, path: str | Path) -> None:
        path = resolve(path)
        ensure_dir(path.parent)
        torch.save(
            {"state_dict": self.state_dict(),
             "n_features": self.n_features},
            path,
        )

    @classmethod
    def load(cls, path: str | Path, hidden_dims=None, dropout=0.3) -> "MLP":
        ckpt = torch.load(resolve(path), map_location="cpu")
        model = cls(ckpt["n_features"], hidden_dims=hidden_dims, dropout=dropout)
        model.load_state_dict(ckpt["state_dict"])
        device = get_device()
        return model.to(device) if device else model


def build_mlp(n_features: int, cfg: dict) -> MLP:
    m = MLP(
        n_features=n_features,
        hidden_dims=cfg["mlp"]["hidden_dims"],
        dropout=cfg["mlp"]["dropout"],
    )
    device = get_device()
    return m.to(device) if device else m
