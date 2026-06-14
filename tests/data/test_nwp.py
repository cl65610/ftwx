import numpy as np
import pytest
import xarray as xr
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

from src.data.nwp import FIELD_MAP, NWPField, fetch_nwp_field


def _fake_da(shape: tuple[int, int] = (50, 60)) -> xr.DataArray:
    ny, nx = shape
    lats = np.linspace(38.0, 39.5, ny)
    lons = np.linspace(280.0, 283.0, nx)
    lon2d, lat2d = np.meshgrid(lons, lats)
    data = np.random.rand(ny, nx).astype(np.float32)
    return xr.DataArray(
        data,
        dims=["y", "x"],
        coords={
            "latitude": (["y", "x"], lat2d.astype(np.float32)),
            "longitude": (["y", "x"], lon2d.astype(np.float32)),
        },
    )


def test_field_map_has_required_fields():
    required = {"qpf1h", "refc", "cape", "cin", "pwat", "tmp2m", "dpt2m"}
    assert required <= set(FIELD_MAP.keys())


def test_field_map_entries_have_units():
    for alias, (herbie_str, units) in FIELD_MAP.items():
        assert herbie_str.startswith(":"), f"{alias}: herbie_str should start with ':'"
        assert units, f"{alias}: units must not be empty"


@patch("src.data.nwp.Herbie")
def test_fetch_nwp_field_returns_nwpfield(mock_herbie_cls):
    mock_h = MagicMock()
    mock_herbie_cls.return_value = mock_h
    mock_h.xarray.return_value = xr.Dataset({"tp": _fake_da()})

    run_time = datetime(2024, 7, 15, 18, tzinfo=timezone.utc)
    result = fetch_nwp_field("hrrr", "qpf1h", run_time, fxx=1)

    assert isinstance(result, NWPField)
    assert result.field == "qpf1h"
    assert result.units == "mm"
    assert result.fxx == 1
    assert result.model == "hrrr"
    assert isinstance(result.data, xr.DataArray)


@patch("src.data.nwp.Herbie")
def test_fetch_nwp_field_normalizes_longitude(mock_herbie_cls):
    mock_h = MagicMock()
    mock_herbie_cls.return_value = mock_h
    mock_h.xarray.return_value = xr.Dataset({"tp": _fake_da()})

    run_time = datetime(2024, 7, 15, 18, tzinfo=timezone.utc)
    result = fetch_nwp_field("hrrr", "qpf1h", run_time, fxx=1)

    lon_vals = result.data.coords["longitude"].values
    assert lon_vals.max() <= 180.0, "Longitudes should be normalized to -180..180"


@patch("src.data.nwp.Herbie")
def test_fetch_nwp_field_clamps_negative_qpf(mock_herbie_cls):
    mock_h = MagicMock()
    mock_herbie_cls.return_value = mock_h
    da = _fake_da()
    bad_data = da.values.copy()
    bad_data[0, 0] = -254.0
    da = da.copy(data=bad_data)
    mock_h.xarray.return_value = xr.Dataset({"tp": da})

    run_time = datetime(2024, 7, 15, 18, tzinfo=timezone.utc)
    result = fetch_nwp_field("hrrr", "qpf1h", run_time, fxx=1)

    assert result.data.values.min() >= 0.0


@patch("src.data.nwp.Herbie")
def test_fetch_nwp_field_clips_to_bbox(mock_herbie_cls):
    mock_h = MagicMock()
    mock_herbie_cls.return_value = mock_h
    mock_h.xarray.return_value = xr.Dataset({"tp": _fake_da(shape=(100, 120))})

    run_time = datetime(2024, 7, 15, 18, tzinfo=timezone.utc)
    bbox = (-80.0, 38.5, -78.0, 39.0)
    result = fetch_nwp_field("hrrr", "qpf1h", run_time, fxx=1, bbox=bbox)

    assert result.data.shape[0] < 100 or result.data.shape[1] < 120


def test_fetch_nwp_field_unknown_field_raises():
    with pytest.raises(KeyError):
        fetch_nwp_field("hrrr", "nonexistent_field",
                        datetime(2024, 7, 15, 18, tzinfo=timezone.utc), fxx=1)
