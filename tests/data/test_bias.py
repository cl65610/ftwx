import numpy as np
import pandas as pd
import pytest

from src.data.bias import compute_bias, qc_flag_cocorahs


def test_compute_bias_positive_when_nwp_underestimates():
    obs = np.array([[10.0, 20.0], [5.0, 0.0]], dtype=np.float32)
    nwp = np.array([[8.0, 15.0], [5.0, 0.0]], dtype=np.float32)
    bias = compute_bias(nwp, obs)
    assert bias[0, 0] == pytest.approx(2.0)
    assert bias[0, 1] == pytest.approx(5.0)
    assert bias[1, 1] == pytest.approx(0.0)


def test_compute_bias_negative_when_nwp_overestimates():
    obs = np.array([[3.0]], dtype=np.float32)
    nwp = np.array([[8.0]], dtype=np.float32)
    bias = compute_bias(nwp, obs)
    assert bias[0, 0] == pytest.approx(-5.0)


def test_compute_bias_output_dtype():
    obs = np.ones((4, 4), dtype=np.float64)
    nwp = np.zeros((4, 4), dtype=np.float64)
    result = compute_bias(nwp, obs)
    assert result.dtype == np.float32


def test_compute_bias_propagates_nan():
    obs = np.array([[np.nan, 5.0]], dtype=np.float32)
    nwp = np.array([[3.0, 2.0]], dtype=np.float32)
    bias = compute_bias(nwp, obs)
    assert np.isnan(bias[0, 0])
    assert bias[0, 1] == pytest.approx(3.0)


def test_qc_flag_cocorahs_flags_large_disagreement():
    mrms_lat = np.array([[38.0, 38.0], [39.0, 39.0]], dtype=np.float32)
    mrms_lon = np.array([[-77.5, -76.5], [-77.5, -76.5]], dtype=np.float32)
    mrms_qpe = np.array([[5.0, 5.0], [5.0, 5.0]], dtype=np.float32)

    gauges = pd.DataFrame({
        "Latitude": [38.0],
        "Longitude": [-77.5],
        "precip_mm": [30.0],
    })

    mask = qc_flag_cocorahs(mrms_qpe, mrms_lat, mrms_lon, gauges, threshold_mm=10.0)

    assert mask.shape == mrms_qpe.shape
    assert mask[0, 0]


def test_qc_flag_cocorahs_no_flags_when_agreement():
    mrms_lat = np.array([[38.0, 38.0]], dtype=np.float32)
    mrms_lon = np.array([[-77.5, -76.5]], dtype=np.float32)
    mrms_qpe = np.array([[5.0, 5.0]], dtype=np.float32)

    gauges = pd.DataFrame({
        "Latitude": [38.0],
        "Longitude": [-77.5],
        "precip_mm": [5.5],
    })

    mask = qc_flag_cocorahs(mrms_qpe, mrms_lat, mrms_lon, gauges, threshold_mm=10.0)
    assert not mask.any()
