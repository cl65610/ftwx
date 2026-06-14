import gzip
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import xarray as xr

from src.data.mrms import fetch_mrms_qpe, mrms_url


def test_mrms_url_format():
    t = datetime(2024, 7, 15, 12, tzinfo=timezone.utc)
    url = mrms_url(t)
    assert "20240715" in url
    assert "120000" in url
    assert "MultiSensor_QPE_01H_Pass2" in url
    assert url.startswith("https://noaa-mrms-pds.s3.amazonaws.com")


def test_mrms_url_zero_padded_hour():
    t = datetime(2024, 7, 15, 6, tzinfo=timezone.utc)
    url = mrms_url(t)
    assert "060000" in url


@patch("src.data.mrms.xr.open_dataset")
@patch("src.data.mrms.requests.get")
def test_fetch_mrms_qpe_returns_dataarray(mock_get, mock_open_ds):
    fake_content = gzip.compress(b"fake_grib2")
    mock_resp = MagicMock()
    mock_resp.content = fake_content
    mock_resp.raise_for_status = MagicMock()
    mock_get.return_value = mock_resp

    lats = np.linspace(36.5, 40.5, 400)
    lons = np.linspace(-80.5, -74.5, 600)
    data = np.random.rand(400, 600).astype(np.float32)
    fake_da = xr.DataArray(
        data,
        dims=["latitude", "longitude"],
        coords={"latitude": lats, "longitude": lons},
        name="unknown",
    )
    mock_open_ds.return_value = xr.Dataset({"unknown": fake_da})

    t = datetime(2024, 7, 15, 12, tzinfo=timezone.utc)
    result = fetch_mrms_qpe(t)

    assert isinstance(result, xr.DataArray)
    assert result.dtype == np.float32


@patch("src.data.mrms.xr.open_dataset")
@patch("src.data.mrms.requests.get")
def test_fetch_mrms_qpe_raises_on_http_error(mock_get, mock_open_ds):
    import requests
    mock_resp = MagicMock()
    mock_resp.raise_for_status.side_effect = requests.HTTPError("404")
    mock_get.return_value = mock_resp

    t = datetime(2024, 7, 15, 12, tzinfo=timezone.utc)
    with pytest.raises(Exception):
        fetch_mrms_qpe(t)
