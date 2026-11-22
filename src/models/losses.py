"""Loss functions for training under severe class imbalance.

Two strategies, selectable from ``config.yaml``:

* **Weighted BCE** — ``BCEWithLogitsLoss`` with ``pos_weight = n_neg / n_pos`` so a
  missed fraud costs as much as ~hundreds of false positives. Simple and strong.
* **Focal loss** (Lin et al., 2017) — down-weights easy, well-classified examples so
  training concentrates on the hard, ambiguous cases near the decision boundary —
  exactly the overlap-region frauds identified during EDA. Useful when the weighted
  BCE saturates on easy negatives.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Binary focal loss operating on raw logits.

    Args:
        gamma: focusing parameter; higher -> more down-weighting of easy examples.
        pos_weight: optional weight for the positive (fraud) class.
    """

    def __init__(self, gamma: float = 2.0, pos_weight: torch.Tensor | None = None):
        super().__init__()
        self.gamma = gamma
        self.register_buffer(
            "pos_weight",
            pos_weight if pos_weight is not None else torch.tensor(1.0),
        )

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Per-element BCE (with class weighting) without reduction.
        bce = F.binary_cross_entropy_with_logits(
            logits, targets, pos_weight=self.pos_weight, reduction="none"
        )
        # p_t = probability assigned to the true class.
        p = torch.sigmoid(logits)
        p_t = targets * p + (1 - targets) * (1 - p)
        focal_factor = (1.0 - p_t).clamp(min=1e-6) ** self.gamma
        return (focal_factor * bce).mean()


def build_loss(cfg: dict, pos_weight_value: float, device) -> nn.Module:
    """Construct the training loss from config and the data-derived pos_weight."""
    # Resolve "auto" pos_weight to n_neg / n_pos computed from the training split.
    configured = cfg["mlp"]["pos_weight"]
    pw = pos_weight_value if configured == "auto" else float(configured)
    pos_weight = torch.tensor([pw], dtype=torch.float32)
    if device is not None:
        pos_weight = pos_weight.to(device)

    if cfg["mlp"].get("focal_loss", False):
        loss = FocalLoss(gamma=cfg["mlp"]["focal_gamma"], pos_weight=pos_weight)
    else:
        loss = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    if device is not None:
        loss = loss.to(device)
    print(f"[loss] using {type(loss).__name__} (pos_weight={pw:.1f}, "
          f"focal={cfg['mlp'].get('focal_loss', False)})")
    return loss
