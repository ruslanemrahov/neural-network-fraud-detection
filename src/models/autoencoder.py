"""Autoencoder for unsupervised fraud detection (PyTorch).

Idea
----
Train the autoencoder to reconstruct **only legitimate** transactions. It learns
the manifold of "normal" behaviour. At inference, fraud — being out-of-distribution
— reconstructs poorly, so a **high reconstruction error** signals anomaly.

This complements the supervised MLP: it needs no fraud labels at training time and
can flag novel fraud patterns the MLP never saw.

The raw per-sample MSE is turned into a bounded anomaly score in ``[0, 1]`` by
dividing by a high percentile of the *normal* training errors (calibrated after
training). This keeps the common ``predict_proba`` interface and preserves ranking,
which is what PR-AUC cares about.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from src.utils.common import ensure_dir, get_device, resolve


class AutoEncoder(nn.Module):
    def __init__(self, n_features: int, hidden_dims: list[int] | None = None):
        super().__init__()
        hidden_dims = hidden_dims or [20, 14, 7]
        self.name = "autoencoder"
        self.n_features = n_features

        # Encoder: n_features -> ... -> bottleneck
        enc: list[nn.Module] = []
        prev = n_features
        for h in hidden_dims:
            enc += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        self.encoder = nn.Sequential(*enc)

        # Decoder mirrors the encoder: bottleneck -> ... -> n_features
        dec: list[nn.Module] = []
        for h in reversed(hidden_dims[:-1]):
            dec += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        dec.append(nn.Linear(prev, n_features))  # linear output (reconstruction)
        self.decoder = nn.Sequential(*dec)

        # Calibration constant (set after training); 1.0 until calibrated.
        self.register_buffer("score_scale", torch.tensor(1.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))

    # --- scoring ----------------------------------------------------------- #
    @torch.no_grad()
    def reconstruction_error(self, X: np.ndarray, batch_size: int = 8192) -> np.ndarray:
        """Per-sample mean squared reconstruction error."""
        self.eval()
        device = next(self.parameters()).device
        X_t = torch.as_tensor(np.asarray(X), dtype=torch.float32)
        errs = []
        for i in range(0, len(X_t), batch_size):
            batch = X_t[i:i + batch_size].to(device)
            recon = self(batch)
            mse = ((recon - batch) ** 2).mean(dim=1)
            errs.append(mse.cpu().numpy())
        return np.concatenate(errs) if errs else np.array([])

    def calibrate(self, normal_errors: np.ndarray, percentile: float = 99.0) -> None:
        """Set the score scale from a high percentile of normal-sample errors."""
        scale = float(np.percentile(normal_errors, percentile))
        self.score_scale = torch.tensor(max(scale, 1e-8))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Bounded anomaly score in [0, 1] (monotone in reconstruction error)."""
        err = self.reconstruction_error(X)
        return np.clip(err / float(self.score_scale), 0.0, 1.0)

    # --- persistence ------------------------------------------------------- #
    def save(self, path: str | Path) -> None:
        path = resolve(path)
        ensure_dir(path.parent)
        torch.save({"state_dict": self.state_dict(),
                    "n_features": self.n_features}, path)

    @classmethod
    def load(cls, path: str | Path, hidden_dims=None) -> "AutoEncoder":
        ckpt = torch.load(resolve(path), map_location="cpu")
        model = cls(ckpt["n_features"], hidden_dims=hidden_dims)
        model.load_state_dict(ckpt["state_dict"])
        device = get_device()
        return model.to(device) if device else model


def build_autoencoder(n_features: int, cfg: dict) -> AutoEncoder:
    m = AutoEncoder(n_features=n_features, hidden_dims=cfg["autoencoder"]["hidden_dims"])
    device = get_device()
    return m.to(device) if device else m
