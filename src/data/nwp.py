from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Literal

import numpy as np
import xarray as xr
from herbie import Herbie

Model = Literal["hrrr", "nam"]

FIELD_MAP: dict[str, tuple[str, str]] = {
    "qpf1h": (":APCP:surface:0-1", "mm"),
    "refc":  (":REFC:entire",      "dBZ"),
    "cape":  (":CAPE:surface",     "J/kg"),
    "cin":   (":CIN:surface",      "J/kg"),
    "pwat":  (":PWAT:entire",      "mm"),
    "tmp2m": (":TMP:2 m",         "K"),
    "dpt2m": (":DPT:2 m",         "K"),
}


def _product(model: Model) -> str:
    return "sfc" if model == "hrrr" else "conusnest.hiresf"


@dataclass
class NWPField:
    data: xr.DataArray
    field: str
    model: Model
    run_time: datetime
    fxx: int
    units: str


def fetch_nwp_field(
    model: Model,
    field: str,
    run_time: datetime,
    fxx: int,
    bbox: tuple[float, float, float, float] | None = None,
) -> NWPField:
    """Fetch a single NWP field for one forecast hour via Herbie.

    bbox: (min_lon, min_lat, max_lon, max_lat) in -180..180. If None, full CONUS.
    Herbie is imported lazily so this module loads without eccodes present.
    """
    herbie_str, units = FIELD_MAP[field]
    H = Herbie(
        run_time.replace(tzinfo=None),
        model=model,
        product=_product(model),
        fxx=fxx,
        verbose=False,
    )
    ds = H.xarray(herbie_str, remove_grib=True)

    var = next(iter(ds.data_vars))
    da: xr.DataArray = ds[var]

    lon_raw = da.coords["longitude"].values
    lon_norm = np.where(lon_raw > 180, lon_raw - 360, lon_raw).astype(np.float32)
    da = da.assign_coords(longitude=(da.coords["longitude"].dims, lon_norm))

    if units == "mm":
        da = da.clip(min=0.0)

    if bbox is not None:
        min_lon, min_lat, max_lon, max_lat = bbox
        lat = da.coords["latitude"].values
        lon = da.coords["longitude"].values
        mask = (
            (lat >= min_lat) & (lat <= max_lat)
            & (lon >= min_lon) & (lon <= max_lon)
        )
        rows = np.where(np.any(mask, axis=1))[0]
        cols = np.where(np.any(mask, axis=0))[0]
        if rows.size == 0 or cols.size == 0:
            raise ValueError(f"No HRRR/NAM grid points within bbox {bbox}")
        y_dim, x_dim = da.dims[0], da.dims[1]
        da = da.isel({
            y_dim: slice(int(rows[0]), int(rows[-1]) + 1),
            x_dim: slice(int(cols[0]), int(cols[-1]) + 1),
        })

    return NWPField(
        data=da.astype(np.float32),
        field=field,
        model=model,
        run_time=run_time,
        fxx=fxx,
        units=units,
    )
