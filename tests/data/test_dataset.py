from pathlib import Path

import numpy as np
import torch

from src.data.dataset import BiasCorrectSample, BiasDataset, save_sample


def _make_sample(
    n_channels: int = 7,
    height: int = 400,
    width: int = 600,
    with_mask: bool = False,
) -> BiasCorrectSample:
    features = np.random.rand(n_channels, height, width).astype(np.float32)
    target = np.random.rand(height, width).astype(np.float32)
    qc_mask = np.zeros((height, width), dtype=bool) if with_mask else None
    return BiasCorrectSample(
        features=features,
        target=target,
        valid_time="2024-07-15T12:00:00",
        model="hrrr",
        qc_mask=qc_mask,
    )


def test_save_and_load_roundtrip(tmp_path: Path):
    sample = _make_sample()
    path = tmp_path / "sample_001.npz"
    save_sample(path, sample)

    dataset = BiasDataset(tmp_path)
    assert len(dataset) == 1

    features, target = dataset[0]
    assert isinstance(features, torch.Tensor)
    assert isinstance(target, torch.Tensor)
    np.testing.assert_allclose(features.numpy(), sample.features, rtol=1e-5)
    np.testing.assert_allclose(target.numpy(), sample.target, rtol=1e-5)


def test_dataset_len_matches_file_count(tmp_path: Path):
    for i in range(3):
        save_sample(tmp_path / f"sample_{i:03d}.npz", _make_sample())
    dataset = BiasDataset(tmp_path)
    assert len(dataset) == 3


def test_dataset_getitem_shapes(tmp_path: Path):
    sample = _make_sample(n_channels=7, height=400, width=600)
    save_sample(tmp_path / "s.npz", sample)
    dataset = BiasDataset(tmp_path)
    features, target = dataset[0]
    assert features.shape == (7, 400, 600)
    assert target.shape == (400, 600)


def test_dataset_getitem_dtype_float32(tmp_path: Path):
    save_sample(tmp_path / "s.npz", _make_sample())
    dataset = BiasDataset(tmp_path)
    features, target = dataset[0]
    assert features.dtype == torch.float32
    assert target.dtype == torch.float32


def test_save_sample_with_qc_mask(tmp_path: Path):
    sample = _make_sample(with_mask=True)
    path = tmp_path / "s.npz"
    save_sample(path, sample)
    data = np.load(path)
    assert "qc_mask" in data


def test_empty_dataset_has_len_zero(tmp_path: Path):
    dataset = BiasDataset(tmp_path)
    assert len(dataset) == 0
