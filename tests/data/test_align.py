import numpy as np
import xarray as xr

from src.data.align import regrid_to_mrms
from src.data.grid import dmv_mrms_lats, dmv_mrms_lons


def _fake_hrrr_da(ny: int = 80, nx: int = 100) -> xr.DataArray:
    lats = np.linspace(37.0, 40.0, ny) + np.random.rand(ny) * 0.01
    lons = np.linspace(-80.0, -75.0, nx) + np.random.rand(nx) * 0.01
    lon2d, lat2d = np.meshgrid(lons, lats)
    data = np.ones((ny, nx), dtype=np.float32) * 5.0
    return xr.DataArray(
        data,
        dims=["y", "x"],
        coords={
            "latitude": (["y", "x"], lat2d.astype(np.float32)),
            "longitude": (["y", "x"], lon2d.astype(np.float32)),
        },
    )


def test_regrid_returns_correct_shape():
    target_lats = dmv_mrms_lats()
    target_lons = dmv_mrms_lons()
    lon2d, lat2d = np.meshgrid(target_lons, target_lats)

    result = regrid_to_mrms(_fake_hrrr_da(), lat2d, lon2d)

    assert result.shape == lat2d.shape
    assert result.dtype == np.float32


def test_regrid_uniform_field_preserved():
    target_lats = dmv_mrms_lats()
    target_lons = dmv_mrms_lons()
    lon2d, lat2d = np.meshgrid(target_lons, target_lats)

    result = regrid_to_mrms(_fake_hrrr_da(), lat2d, lon2d)

    interior = result[10:-10, 10:-10]
    valid = interior[~np.isnan(interior)]
    assert len(valid) > 0
    assert np.allclose(valid, 5.0, atol=0.5)


def test_regrid_output_float32():
    target_lats = dmv_mrms_lats()
    target_lons = dmv_mrms_lons()
    lon2d, lat2d = np.meshgrid(target_lons, target_lats)
    result = regrid_to_mrms(_fake_hrrr_da(), lat2d, lon2d)
    assert result.dtype == np.float32
