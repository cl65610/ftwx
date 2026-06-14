from __future__ import annotations

import gzip
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
import requests
import xarray as xr

_S3_BASE = (
    "https://noaa-mrms-pds.s3.amazonaws.com"
    "/CONUS/MultiSensor_QPE_01H_Pass2_00.00"
)


def mrms_url(valid_time: datetime) -> str:
    """Return the S3 HTTP URL for the MRMS 1H QPE Pass2 file at valid_time."""
    date_str = valid_time.strftime("%Y%m%d")
    time_str = valid_time.strftime("%H%M%S")
    filename = (
        f"MRMS_MultiSensor_QPE_01H_Pass2_00.00_{date_str}-{time_str}.grib2.gz"
    )
    return f"{_S3_BASE}/{date_str}/{filename}"


def fetch_mrms_qpe(valid_time: datetime) -> xr.DataArray:
    """Fetch MRMS 1-hour MultiSensor QPE Pass2 for valid_time.

    Downloads gzip-compressed grib2 from NOAA S3 (no credentials needed),
    decompresses, and reads with cfgrib via xarray.

    Returns a float32 DataArray with dims (latitude, longitude) in mm.
    cfgrib must be importable (requires eccodes: brew install eccodes).
    """
    url = mrms_url(valid_time)
    response = requests.get(url, timeout=120)
    response.raise_for_status()

    raw = gzip.decompress(response.content)
    tmp = tempfile.NamedTemporaryFile(suffix=".grib2", delete=False)
    try:
        tmp.write(raw)
        tmp.close()
        ds = xr.open_dataset(
            tmp.name,
            engine="cfgrib",
            backend_kwargs={"indexpath": ""},
        )
        var = next(iter(ds.data_vars))
        da: xr.DataArray = ds[var]
        return da.astype(np.float32)
    finally:
        Path(tmp.name).unlink(missing_ok=True)
