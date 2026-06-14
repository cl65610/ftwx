from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass
class BiasCorrectSample:
    features: np.ndarray        # shape (C, H, W) — stacked NWP fields on MRMS grid
    target: np.ndarray          # shape (H, W) — bias field: obs_qpe − nwp_qpf (mm)
    valid_time: str             # ISO-8601 string
    model: str                  # "hrrr" or "nam"
    qc_mask: Optional[np.ndarray] = None  # shape (H, W), True = unreliable MRMS cell


def save_sample(path: Path, sample: BiasCorrectSample) -> None:
    """Save a BiasCorrectSample to a compressed .npz file."""
    arrays: dict[str, np.ndarray] = {
        "features": sample.features,
        "target": sample.target,
    }
    if sample.qc_mask is not None:
        arrays["qc_mask"] = sample.qc_mask
    np.savez_compressed(path, **arrays)


class BiasDataset(Dataset):
    """Loads pre-computed (features, target) .npz pairs for training."""

    def __init__(self, data_dir: Path) -> None:
        self.samples = sorted(Path(data_dir).glob("*.npz"))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        data = np.load(self.samples[idx])
        features = torch.from_numpy(data["features"]).float()
        target = torch.from_numpy(data["target"]).float()
        return features, target
