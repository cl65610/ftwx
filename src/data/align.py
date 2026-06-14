from __future__ import annotations

import numpy as np
import xarray as xr
from scipy.interpolate import griddata


def regrid_to_mrms(
    source: xr.DataArray,
    target_lat: np.ndarray,
    target_lon: np.ndarray,
) -> np.ndarray:
    """Interpolate source DataArray (2D LCC lat/lon) onto a target lat-lon grid.

    source must have 2D 'latitude' and 'longitude' coordinates (e.g., HRRR output).
    target_lat and target_lon are 2D arrays of the same shape (e.g., from meshgrid).

    Returns float32 array shaped like target_lat, with NaN where source does not
    cover the target (extrapolation points).
    """
    src_lat = source.coords["latitude"].values.ravel()
    src_lon = source.coords["longitude"].values.ravel()
    src_data = source.values.ravel().astype(np.float32)

    valid = ~np.isnan(src_data)

    result = griddata(
        (src_lat[valid], src_lon[valid]),
        src_data[valid],
        (target_lat, target_lon),
        method="linear",
        fill_value=np.nan,
    )
    return result.astype(np.float32)
