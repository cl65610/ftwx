from __future__ import annotations

import numpy as np

DMV_LON_MIN = -84.0
DMV_LAT_MIN = 36.5
DMV_LON_MAX = -74.5
DMV_LAT_MAX = 40.5
DMV_BBOX: tuple[float, float, float, float] = (
    DMV_LON_MIN, DMV_LAT_MIN, DMV_LON_MAX, DMV_LAT_MAX
)

MRMS_RES: float = 0.01


def dmv_mrms_lats() -> np.ndarray:
    """1D array of MRMS latitude values covering the DMV bounding box."""
    n = round((DMV_LAT_MAX - DMV_LAT_MIN) / MRMS_RES) + 1
    return np.linspace(DMV_LAT_MIN, DMV_LAT_MAX, n, dtype=np.float64)


def dmv_mrms_lons() -> np.ndarray:
    """1D array of MRMS longitude values covering the DMV bounding box."""
    n = round((DMV_LON_MAX - DMV_LON_MIN) / MRMS_RES) + 1
    return np.linspace(DMV_LON_MIN, DMV_LON_MAX, n, dtype=np.float64)
