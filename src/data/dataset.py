"""Thin PyTorch Dataset/DataLoader wrappers around the prepared numpy arrays."""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


class TabularDataset(Dataset):
    """Wraps feature matrix X and label vector y as float32 tensors."""

    def __init__(self, X: np.ndarray, y: np.ndarray | None = None):
        self.X = torch.as_tensor(np.asarray(X), dtype=torch.float32)
        self.y = (
            torch.as_tensor(np.asarray(y), dtype=torch.float32).view(-1, 1)
            if y is not None
            else None
        )

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int):
        if self.y is None:
            return self.X[idx]
        return self.X[idx], self.y[idx]


def make_loader(
    X: np.ndarray,
    y: np.ndarray | None = None,
    batch_size: int = 2048,
    shuffle: bool = False,
) -> DataLoader:
    return DataLoader(TabularDataset(X, y), batch_size=batch_size, shuffle=shuffle)
