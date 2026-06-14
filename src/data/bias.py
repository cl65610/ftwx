from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.interpolate import griddata


def compute_bias(
    nwp_qpf: np.ndarray,
    obs_qpe: np.ndarray,
) -> np.ndarray:
    """Return observed QPE minus NWP QPF on the same grid.

    Positive = NWP underestimated. Negative = NWP overestimated.
    NaN propagates from either input. Both arrays must be on the MRMS grid
    in the same units (mm).
    """
    return (obs_qpe - nwp_qpf).astype(np.float32)


def qc_flag_cocorahs(
    mrms_qpe: np.ndarray,
    mrms_lat: np.ndarray,
    mrms_lon: np.ndarray,
    gauges: pd.DataFrame,
    threshold_mm: float = 10.0,
) -> np.ndarray:
    """Return boolean mask flagging MRMS cells with likely radar artifacts.

    For each MRMS grid cell, finds the nearest CoCoRaHS gauge (by nearest-
    neighbor interpolation) and flags cells where |MRMS − gauge| > threshold_mm.
    Returns array of same shape as mrms_qpe; True = potentially unreliable.

    gauges must have columns: Latitude, Longitude, precip_mm.
    """
    gauge_lat = gauges["Latitude"].values.astype(np.float64)
    gauge_lon = gauges["Longitude"].values.astype(np.float64)
    gauge_val = gauges["precip_mm"].values.astype(np.float64)

    gauge_on_grid = griddata(
        (gauge_lat, gauge_lon),
        gauge_val,
        (mrms_lat.astype(np.float64), mrms_lon.astype(np.float64)),
        method="nearest",
    )

    disagreement = np.abs(mrms_qpe.astype(np.float64) - gauge_on_grid)
    return (disagreement > threshold_mm).astype(bool)
