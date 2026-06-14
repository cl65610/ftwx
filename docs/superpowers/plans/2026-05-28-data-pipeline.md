# Data Pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the full data pipeline: HRRR/NAM fetching via Herbie, MRMS QPE ingestion from NOAA S3, CoCoRaHS gauge client, grid alignment from HRRR LCC to MRMS lat-lon, bias computation, and a PyTorch Dataset class.

**Architecture:** Each data source is its own module in `src/data/`. The NWP fetcher is adapted from `/Users/codylaminack/code/wx-assist/src/wx_assist/data/model.py` (production-tested Herbie wrapper); the key change is returning xarray DataArrays with 2D lat/lon coordinates instead of plain numpy arrays, so the alignment step can interpolate. MRMS is downloaded from NOAA's public S3 bucket as gzip-compressed grib2 and read with cfgrib. CoCoRaHS uses requests + pandas. Alignment uses scipy.interpolate.griddata to project HRRR's Lambert Conformal Conic grid onto the MRMS lat-lon grid. Processed (features, target) pairs are saved as .npz files and loaded by a PyTorch Dataset.

**Tech Stack:** herbie-data, cfgrib (+ system eccodes), requests, xarray, numpy, scipy, pandas, torch

---

## System Prerequisite: eccodes

cfgrib requires the eccodes C library to read grib2 files. Install it before running any tasks:

```bash
brew install eccodes
```

Verify:
```bash
python -c "import cfgrib; print('cfgrib ok')"
```

---

## File Map

**Create:**
- `src/data/nwp.py` — HRRR/NAM fetcher via Herbie (adapted from wx-assist); returns `NWPField` with xarray DataArray
- `src/data/mrms.py` — MRMS QPE fetcher from NOAA S3; returns xarray DataArray
- `src/data/cocorahs.py` — CoCoRaHS CSV API client; returns pandas DataFrame
- `src/data/grid.py` — DMV bounding box constants + MRMS grid definition
- `src/data/align.py` — regrid from HRRR LCC to MRMS lat-lon using scipy griddata
- `src/data/bias.py` — bias computation (obs − NWP) + CoCoRaHS QC flagging
- `src/data/dataset.py` — PyTorch Dataset that loads pre-computed .npz pairs
- `tests/data/__init__.py`
- `tests/data/test_nwp.py`
- `tests/data/test_mrms.py`
- `tests/data/test_cocorahs.py`
- `tests/data/test_grid.py`
- `tests/data/test_align.py`
- `tests/data/test_bias.py`
- `tests/data/test_dataset.py`

**Modify:**
- `pyproject.toml` — add `requests>=2.31.0`, `cfgrib>=0.9.10`

---

## Task 1: Add Dependencies

**Files:**
- Modify: `pyproject.toml`

- [ ] **Step 1: Write the test (verify imports work after install)**

Create `tests/data/__init__.py` (empty) and `tests/data/test_nwp.py` with just an import check:

```python
# tests/data/__init__.py
# (empty)
```

```python
# tests/data/test_imports.py  ← temporary, delete after Task 1
def test_requests_importable():
    import requests
    assert requests.__version__

def test_cfgrib_importable():
    import cfgrib
    assert cfgrib.__version__
```

- [ ] **Step 2: Run to verify it fails**

```bash
uv run pytest tests/data/test_imports.py -v
```

Expected: `ModuleNotFoundError: No module named 'requests'` or similar.

- [ ] **Step 3: Add deps to pyproject.toml**

In `pyproject.toml`, add to the `dependencies` list:

```toml
dependencies = [
    "torch>=2.3.0",
    "transformers>=4.40.0",
    "peft>=0.10.0",
    "accelerate>=0.29.0",
    "herbie-data>=2024.3.0",
    "xarray>=2024.1.0",
    "numpy>=1.26.0",
    "scipy>=1.13.0",
    "pandas>=2.2.0",
    "pyproj>=3.6.0",
    "matplotlib>=3.8.0",
    "pyyaml>=6.0",
    "tqdm>=4.66.0",
    "huggingface-hub>=0.22.0",
    "requests>=2.31.0",
    "cfgrib>=0.9.10",
]
```

- [ ] **Step 4: Install**

```bash
uv sync
```

Expected: resolves and installs `requests` and `cfgrib`. If cfgrib fails with an eccodes error, run `brew install eccodes` first, then retry.

- [ ] **Step 5: Verify imports pass**

```bash
uv run pytest tests/data/test_imports.py -v
```

Expected: both tests PASS.

- [ ] **Step 6: Delete the temporary test file and commit**

```bash
rm tests/data/test_imports.py
git add pyproject.toml uv.lock tests/data/__init__.py
git commit -m "chore: add requests and cfgrib dependencies"
```

---

## Task 2: NWP Fetcher

**Files:**
- Create: `src/data/nwp.py`
- Create: `tests/data/test_nwp.py`

This module is adapted from `/Users/codylaminack/code/wx-assist/src/wx_assist/data/model.py`.
Key differences from wx-assist: synchronous (no asyncio), metric units throughout, returns xarray DataArray with 2D lat/lon coords (needed for regridding), and adds CAPE/CIN/PWAT fields.

- [ ] **Step 1: Write the failing tests**

Create `tests/data/test_nwp.py`:

```python
import numpy as np
import pytest
import xarray as xr
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

from src.data.nwp import FIELD_MAP, NWPField, fetch_nwp_field


def _fake_da(shape: tuple[int, int] = (50, 60)) -> xr.DataArray:
    """Create a fake DataArray matching Herbie's HRRR output structure."""
    ny, nx = shape
    lats = np.linspace(38.0, 39.5, ny)
    lons = np.linspace(280.0, 283.0, nx)  # 0-360 range as HRRR uses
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
    """HRRR longitudes (0-360) must be converted to -180..180."""
    mock_h = MagicMock()
    mock_herbie_cls.return_value = mock_h
    mock_h.xarray.return_value = xr.Dataset({"tp": _fake_da()})

    run_time = datetime(2024, 7, 15, 18, tzinfo=timezone.utc)
    result = fetch_nwp_field("hrrr", "qpf1h", run_time, fxx=1)

    lon_vals = result.data.coords["longitude"].values
    assert lon_vals.max() <= 180.0, "Longitudes should be normalized to -180..180"


@patch("src.data.nwp.Herbie")
def test_fetch_nwp_field_clamps_negative_qpf(mock_herbie_cls):
    """cfgrib reference value (-9999 or similar) should be clamped to 0."""
    mock_h = MagicMock()
    mock_herbie_cls.return_value = mock_h
    da = _fake_da()
    # inject a negative value (cfgrib artifact)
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
    # bbox that covers only part of the fake grid
    bbox = (-80.0, 38.5, -78.0, 39.0)
    result = fetch_nwp_field("hrrr", "qpf1h", run_time, fxx=1, bbox=bbox)

    assert result.data.shape[0] < 100 or result.data.shape[1] < 120


def test_fetch_nwp_field_unknown_field_raises():
    with pytest.raises(KeyError):
        fetch_nwp_field("hrrr", "nonexistent_field",
                        datetime(2024, 7, 15, 18, tzinfo=timezone.utc), fxx=1)
```

- [ ] **Step 2: Run to verify they fail**

```bash
uv run pytest tests/data/test_nwp.py -v
```

Expected: `ModuleNotFoundError: No module named 'src.data.nwp'`

- [ ] **Step 3: Write `src/data/nwp.py`**

```python
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Literal

import numpy as np
import xarray as xr

Model = Literal["hrrr", "nam"]

# Alias → (herbie_search_string, units)
# QPF in mm (kg/m² == mm for water), temps in K, dBZ and J/kg unchanged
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
    data: xr.DataArray  # dims (y, x); coords: latitude (y,x 2D), longitude (y,x 2D, -180..180)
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
    from herbie import Herbie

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

    # HRRR/NAM store longitudes in 0-360; convert to -180..180 for consistency
    lon_raw = da.coords["longitude"].values
    lon_norm = np.where(lon_raw > 180, lon_raw - 360, lon_raw).astype(np.float32)
    da = da.assign_coords(longitude=(da.coords["longitude"].dims, lon_norm))

    # cfgrib can return the GRIB2 reference value (large negative) for no-precip cells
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
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
uv run pytest tests/data/test_nwp.py -v
```

Expected: all 6 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/data/nwp.py tests/data/test_nwp.py
git commit -m "feat(data): add NWP fetcher adapted from wx-assist"
```

---

## Task 3: MRMS QPE Fetcher

**Files:**
- Create: `src/data/mrms.py`
- Create: `tests/data/test_mrms.py`

MRMS MultiSensor QPE 1H Pass2 is available from NOAA's public S3 bucket (no credentials needed).
Files are gzip-compressed grib2. cfgrib reads them after decompression.

S3 HTTP path pattern:
`https://noaa-mrms-pds.s3.amazonaws.com/CONUS/MultiSensor_QPE_01H_Pass2_00.00/{YYYYMMDD}/MRMS_MultiSensor_QPE_01H_Pass2_00.00_{YYYYMMDD}-{HHMMSS}.grib2.gz`

where `{HHMMSS}` is the valid time on the hour (e.g. `120000` for 12:00 UTC).

MRMS grid: ~0.01° lat-lon, full CONUS (3500 rows × 7000 cols). Units: mm.

- [ ] **Step 1: Write the failing tests**

Create `tests/data/test_mrms.py`:

```python
import gzip
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import xarray as xr

from src.data.mrms import fetch_mrms_qpe, mrms_url


def _fake_grib2_gz(tmp_path: Path) -> bytes:
    """Return fake gzip bytes wrapping a minimal valid grib2.

    We can't easily create real grib2 in tests, so we mock cfgrib.open_dataset
    instead of producing real bytes. This function returns a non-empty byte
    string that simulates downloaded content.
    """
    return gzip.compress(b"fake_grib2_content")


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
    # mock HTTP response
    fake_content = gzip.compress(b"fake_grib2")
    mock_resp = MagicMock()
    mock_resp.content = fake_content
    mock_resp.raise_for_status = MagicMock()
    mock_get.return_value = mock_resp

    # mock cfgrib xarray read — return a DataArray on a small grid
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
```

- [ ] **Step 2: Run to verify they fail**

```bash
uv run pytest tests/data/test_mrms.py -v
```

Expected: `ModuleNotFoundError: No module named 'src.data.mrms'`

- [ ] **Step 3: Write `src/data/mrms.py`**

```python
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
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
uv run pytest tests/data/test_mrms.py -v
```

Expected: all 4 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/data/mrms.py tests/data/test_mrms.py
git commit -m "feat(data): add MRMS QPE fetcher from NOAA S3"
```

---

## Task 4: CoCoRaHS Client

**Files:**
- Create: `src/data/cocorahs.py`
- Create: `tests/data/test_cocorahs.py`

CoCoRaHS exposes a CSV export endpoint. Daily reports include station lat/lon and
24-hour precipitation in inches. We convert to mm.

- [ ] **Step 1: Write the failing tests**

Create `tests/data/test_cocorahs.py`:

```python
from datetime import date
from io import StringIO
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from src.data.cocorahs import DMV_STATES, fetch_cocorahs_daily

SAMPLE_CSV = """\
StationNumber,StationName,Latitude,Longitude,ObservationDate,TotalPrecipAmt,NewSnowDepth
MD-MG-100,Test Station MD,39.1,-77.2,2024-07-15,0.52,0.00
VA-FX-200,Test Station VA,38.8,-77.3,2024-07-15,1.10,0.00
DC-DC-1,Test Station DC,38.9,-77.0,2024-07-15,T,0.00
"""


@patch("src.data.cocorahs.requests.get")
def test_fetch_cocorahs_daily_returns_dataframe(mock_get):
    mock_resp = MagicMock()
    mock_resp.text = SAMPLE_CSV
    mock_resp.raise_for_status = MagicMock()
    mock_get.return_value = mock_resp

    df = fetch_cocorahs_daily(date(2024, 7, 15), date(2024, 7, 15))

    assert isinstance(df, pd.DataFrame)
    assert "precip_mm" in df.columns
    assert "Latitude" in df.columns
    assert "Longitude" in df.columns


@patch("src.data.cocorahs.requests.get")
def test_fetch_cocorahs_converts_inches_to_mm(mock_get):
    mock_resp = MagicMock()
    mock_resp.text = SAMPLE_CSV
    mock_resp.raise_for_status = MagicMock()
    mock_get.return_value = mock_resp

    df = fetch_cocorahs_daily(date(2024, 7, 15), date(2024, 7, 15))

    # 0.52 in → 13.208 mm (within float tolerance)
    row = df[df["StationNumber"] == "MD-MG-100"].iloc[0]
    assert abs(row["precip_mm"] - 0.52 * 25.4) < 0.01


@patch("src.data.cocorahs.requests.get")
def test_fetch_cocorahs_drops_trace_precip(mock_get):
    """'T' (trace) is not numeric; those rows should be dropped."""
    mock_resp = MagicMock()
    mock_resp.text = SAMPLE_CSV
    mock_resp.raise_for_status = MagicMock()
    mock_get.return_value = mock_resp

    df = fetch_cocorahs_daily(date(2024, 7, 15), date(2024, 7, 15))

    assert "DC-DC-1" not in df["StationNumber"].values


@patch("src.data.cocorahs.requests.get")
def test_fetch_cocorahs_raises_on_http_error(mock_get):
    import requests
    mock_resp = MagicMock()
    mock_resp.raise_for_status.side_effect = requests.HTTPError("403")
    mock_get.return_value = mock_resp

    with pytest.raises(Exception):
        fetch_cocorahs_daily(date(2024, 7, 15), date(2024, 7, 15))


def test_dmv_states_constant():
    for state in ["MD", "VA", "DC"]:
        assert state in DMV_STATES
```

- [ ] **Step 2: Run to verify they fail**

```bash
uv run pytest tests/data/test_cocorahs.py -v
```

Expected: `ModuleNotFoundError: No module named 'src.data.cocorahs'`

- [ ] **Step 3: Write `src/data/cocorahs.py`**

```python
from __future__ import annotations

from datetime import date
from io import StringIO

import pandas as pd
import requests

DMV_STATES = "MD,VA,DC"

_EXPORT_URL = (
    "https://data.cocorahs.org/cocorahs/export/exportreports.aspx"
)
_KEEP_COLS = [
    "StationNumber", "StationName", "Latitude", "Longitude",
    "ObservationDate", "TotalPrecipAmt",
]


def fetch_cocorahs_daily(
    start_date: date,
    end_date: date,
    states: str = DMV_STATES,
) -> pd.DataFrame:
    """Fetch CoCoRaHS daily reports for the given date range and states.

    Returns a DataFrame with columns: StationNumber, StationName, Latitude,
    Longitude, ObservationDate (datetime), TotalPrecipAmt (inches),
    precip_mm (float). Rows with non-numeric or trace ('T') precipitation
    are dropped.
    """
    params = {
        "ReportType": "Daily",
        "ReportDateType": "reportdate",
        "StartDate": start_date.strftime("%m/%d/%Y"),
        "EndDate": end_date.strftime("%m/%d/%Y"),
        "State": states,
        "County": "",
        "format": "csv",
        "timezoneoffset": "-5",
    }
    response = requests.get(_EXPORT_URL, params=params, timeout=30)
    response.raise_for_status()

    df = pd.read_csv(StringIO(response.text))
    df.columns = df.columns.str.strip()

    # keep only the columns we need (extra columns vary by export version)
    available = [c for c in _KEEP_COLS if c in df.columns]
    df = df[available].copy()

    df["TotalPrecipAmt"] = pd.to_numeric(df["TotalPrecipAmt"], errors="coerce")
    df["precip_mm"] = df["TotalPrecipAmt"] * 25.4
    df["ObservationDate"] = pd.to_datetime(df["ObservationDate"], errors="coerce")

    return df.dropna(subset=["Latitude", "Longitude", "precip_mm"]).reset_index(drop=True)
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
uv run pytest tests/data/test_cocorahs.py -v
```

Expected: all 5 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/data/cocorahs.py tests/data/test_cocorahs.py
git commit -m "feat(data): add CoCoRaHS daily precipitation client"
```

---

## Task 5: Grid Definition + Alignment

**Files:**
- Create: `src/data/grid.py`
- Create: `src/data/align.py`
- Create: `tests/data/test_grid.py`
- Create: `tests/data/test_align.py`

`grid.py` defines the DMV bounding box and the target MRMS lat-lon grid for that region.
`align.py` reprojects a DataArray with 2D LCC lat/lon (HRRR) onto the regular MRMS lat-lon target grid using scipy's griddata.

- [ ] **Step 1: Write the failing tests**

Create `tests/data/test_grid.py`:

```python
import numpy as np
import pytest

from src.data.grid import (
    DMV_BBOX,
    DMV_LAT_MAX,
    DMV_LAT_MIN,
    DMV_LON_MAX,
    DMV_LON_MIN,
    MRMS_RES,
    dmv_mrms_lats,
    dmv_mrms_lons,
)


def test_dmv_bbox_is_four_tuple():
    assert len(DMV_BBOX) == 4
    min_lon, min_lat, max_lon, max_lat = DMV_BBOX
    assert min_lat < max_lat
    assert min_lon < max_lon


def test_dmv_bbox_covers_dc():
    # DC is at ~38.9°N, -77.0°W
    min_lon, min_lat, max_lon, max_lat = DMV_BBOX
    assert min_lat <= 38.9 <= max_lat
    assert min_lon <= -77.0 <= max_lon


def test_mrms_grid_shape():
    lats = dmv_mrms_lats()
    lons = dmv_mrms_lons()
    expected_nlat = round((DMV_LAT_MAX - DMV_LAT_MIN) / MRMS_RES) + 1
    expected_nlon = round((DMV_LON_MAX - DMV_LON_MIN) / MRMS_RES) + 1
    assert len(lats) == expected_nlat
    assert len(lons) == expected_nlon


def test_mrms_grid_resolution():
    lats = dmv_mrms_lats()
    lons = dmv_mrms_lons()
    assert abs((lats[1] - lats[0]) - MRMS_RES) < 1e-6
    assert abs((lons[1] - lons[0]) - MRMS_RES) < 1e-6
```

Create `tests/data/test_align.py`:

```python
import numpy as np
import xarray as xr

from src.data.align import regrid_to_mrms
from src.data.grid import dmv_mrms_lats, dmv_mrms_lons


def _fake_hrrr_da(ny: int = 80, nx: int = 100) -> xr.DataArray:
    """Synthetic DataArray on a slightly irregular grid covering the DMV area."""
    # slightly irregular lat/lon to simulate LCC projection
    lats = np.linspace(37.0, 40.0, ny) + np.random.rand(ny) * 0.01
    lons = np.linspace(-80.0, -75.0, nx) + np.random.rand(nx) * 0.01
    lon2d, lat2d = np.meshgrid(lons, lats)
    data = np.ones((ny, nx), dtype=np.float32) * 5.0  # uniform 5mm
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
    """A uniform source field should produce ~uniform output (with NaN edges)."""
    target_lats = dmv_mrms_lats()
    target_lons = dmv_mrms_lons()
    lon2d, lat2d = np.meshgrid(target_lons, target_lats)

    result = regrid_to_mrms(_fake_hrrr_da(), lat2d, lon2d)

    interior = result[10:-10, 10:-10]  # trim edges where NaN may appear
    valid = interior[~np.isnan(interior)]
    assert len(valid) > 0
    assert np.allclose(valid, 5.0, atol=0.5)


def test_regrid_output_float32():
    target_lats = dmv_mrms_lats()
    target_lons = dmv_mrms_lons()
    lon2d, lat2d = np.meshgrid(target_lons, target_lats)
    result = regrid_to_mrms(_fake_hrrr_da(), lat2d, lon2d)
    assert result.dtype == np.float32
```

- [ ] **Step 2: Run to verify they fail**

```bash
uv run pytest tests/data/test_grid.py tests/data/test_align.py -v
```

Expected: `ModuleNotFoundError` for both.

- [ ] **Step 3: Write `src/data/grid.py`**

```python
from __future__ import annotations

import numpy as np

# DMV bounding box: (min_lon, min_lat, max_lon, max_lat)
DMV_LON_MIN = -80.5
DMV_LAT_MIN = 36.5
DMV_LON_MAX = -74.5
DMV_LAT_MAX = 40.5
DMV_BBOX: tuple[float, float, float, float] = (
    DMV_LON_MIN, DMV_LAT_MIN, DMV_LON_MAX, DMV_LAT_MAX
)

# MRMS native resolution (degrees)
MRMS_RES: float = 0.01


def dmv_mrms_lats() -> np.ndarray:
    """1D array of MRMS latitude values covering the DMV bounding box."""
    n = round((DMV_LAT_MAX - DMV_LAT_MIN) / MRMS_RES) + 1
    return np.linspace(DMV_LAT_MIN, DMV_LAT_MAX, n, dtype=np.float32)


def dmv_mrms_lons() -> np.ndarray:
    """1D array of MRMS longitude values covering the DMV bounding box."""
    n = round((DMV_LON_MAX - DMV_LON_MIN) / MRMS_RES) + 1
    return np.linspace(DMV_LON_MIN, DMV_LON_MAX, n, dtype=np.float32)
```

- [ ] **Step 4: Write `src/data/align.py`**

```python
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
```

- [ ] **Step 5: Run tests to verify they pass**

```bash
uv run pytest tests/data/test_grid.py tests/data/test_align.py -v
```

Expected: all 7 tests PASS.

- [ ] **Step 6: Commit**

```bash
git add src/data/grid.py src/data/align.py tests/data/test_grid.py tests/data/test_align.py
git commit -m "feat(data): add DMV grid definition and HRRR-to-MRMS alignment"
```

---

## Task 6: Bias Computation

**Files:**
- Create: `src/data/bias.py`
- Create: `tests/data/test_bias.py`

`bias.py` has two functions:
- `compute_bias`: element-wise (observed QPE) − (NWP QPF), both on the MRMS grid.
- `qc_flag_cocorahs`: given CoCoRaHS gauge points and MRMS QPE, flags grid cells where the nearest gauge disagrees with MRMS by more than a threshold. Returns a boolean mask (True = potentially unreliable MRMS cell).

- [ ] **Step 1: Write the failing tests**

Create `tests/data/test_bias.py`:

```python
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
    # 2x2 grid, one cell will disagree by > threshold
    mrms_lat = np.array([[38.0, 38.0], [39.0, 39.0]], dtype=np.float32)
    mrms_lon = np.array([[-77.5, -76.5], [-77.5, -76.5]], dtype=np.float32)
    mrms_qpe = np.array([[5.0, 5.0], [5.0, 5.0]], dtype=np.float32)

    # gauge at (38.0, -77.5) reports 30mm — big disagreement with MRMS (5mm)
    gauges = pd.DataFrame({
        "Latitude": [38.0],
        "Longitude": [-77.5],
        "precip_mm": [30.0],
    })

    mask = qc_flag_cocorahs(mrms_qpe, mrms_lat, mrms_lon, gauges, threshold_mm=10.0)

    assert mask.shape == mrms_qpe.shape
    assert mask[0, 0]  # near the gauge with big disagreement


def test_qc_flag_cocorahs_no_flags_when_agreement():
    mrms_lat = np.array([[38.0, 38.0]], dtype=np.float32)
    mrms_lon = np.array([[-77.5, -76.5]], dtype=np.float32)
    mrms_qpe = np.array([[5.0, 5.0]], dtype=np.float32)

    gauges = pd.DataFrame({
        "Latitude": [38.0],
        "Longitude": [-77.5],
        "precip_mm": [5.5],  # within threshold
    })

    mask = qc_flag_cocorahs(mrms_qpe, mrms_lat, mrms_lon, gauges, threshold_mm=10.0)
    assert not mask.any()
```

- [ ] **Step 2: Run to verify they fail**

```bash
uv run pytest tests/data/test_bias.py -v
```

Expected: `ModuleNotFoundError: No module named 'src.data.bias'`

- [ ] **Step 3: Write `src/data/bias.py`**

```python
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
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
uv run pytest tests/data/test_bias.py -v
```

Expected: all 6 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/data/bias.py tests/data/test_bias.py
git commit -m "feat(data): add bias computation and CoCoRaHS QC flagging"
```

---

## Task 7: PyTorch Dataset

**Files:**
- Create: `src/data/dataset.py`
- Create: `tests/data/test_dataset.py`

`BiasDataset` loads pre-computed (features, target) pairs from `.npz` files.
Features are a stack of NWP fields (shape: C × H × W); target is the bias field (H × W).
`save_sample` writes a pair to disk.

- [ ] **Step 1: Write the failing tests**

Create `tests/data/test_dataset.py`:

```python
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

from src.data.dataset import BiasDataset, BiasCorrectSample, save_sample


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
```

- [ ] **Step 2: Run to verify they fail**

```bash
uv run pytest tests/data/test_dataset.py -v
```

Expected: `ModuleNotFoundError: No module named 'src.data.dataset'`

- [ ] **Step 3: Write `src/data/dataset.py`**

```python
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass
class BiasCorrectSample:
    features: np.ndarray        # shape (C, H, W) — stacked NWP fields on MRMS grid
    target: np.ndarray          # shape (H, W) — bias field: obs_qpe − nwp_qpf (mm)
    valid_time: str             # ISO-8601 string
    model: str                  # "hrrr" or "nam"
    qc_mask: Optional[np.ndarray] = None  # shape (H, W), True = unreliable MRMS cell


def save_sample(path: Path, sample: BiasCorrectSample) -> None:
    """Save a BiasCorrectSample to a compressed .npz file."""
    arrays: dict[str, np.ndarray] = {
        "features": sample.features,
        "target": sample.target,
    }
    if sample.qc_mask is not None:
        arrays["qc_mask"] = sample.qc_mask
    np.savez_compressed(path, **arrays)


class BiasDataset(Dataset):
    """Loads pre-computed (features, target) .npz pairs for training.

    Each .npz contains:
      features: float32 array (C, H, W)
      target:   float32 array (H, W)
      qc_mask:  bool array (H, W), optional
    """

    def __init__(self, data_dir: Path) -> None:
        self.samples = sorted(Path(data_dir).glob("*.npz"))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        data = np.load(self.samples[idx])
        features = torch.from_numpy(data["features"]).float()
        target = torch.from_numpy(data["target"]).float()
        return features, target
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
uv run pytest tests/data/test_dataset.py -v
```

Expected: all 6 tests PASS.

- [ ] **Step 5: Run the full test suite to confirm nothing broken**

```bash
uv run pytest -v
```

Expected: all tests PASS (scaffold tests + all data tests).

- [ ] **Step 6: Commit**

```bash
git add src/data/dataset.py tests/data/test_dataset.py
git commit -m "feat(data): add BiasDataset and save_sample for training pairs"
```

---

## Self-Review

**Spec coverage:**
- [x] HRRR/NAM fetching via Herbie → Task 2 (`nwp.py`)
- [x] MRMS QPE from NOAA S3 → Task 3 (`mrms.py`)
- [x] CoCoRaHS gauge client → Task 4 (`cocorahs.py`)
- [x] Grid alignment HRRR LCC → MRMS lat-lon → Task 5 (`align.py`)
- [x] DMV bounding box / grid definition → Task 5 (`grid.py`)
- [x] Bias computation (obs − NWP) → Task 6 (`bias.py`)
- [x] CoCoRaHS QC flagging → Task 6 (`bias.py`)
- [x] PyTorch Dataset loading .npz pairs → Task 7 (`dataset.py`)
- [x] Experimental data source configs (MRMS only / CoCoRaHS / combined) — handled by what gets passed to `compute_bias` / `qc_flag_cocorahs`; no separate config file needed at this stage

**Not covered (next plan — model setup):**
- Prithvi WxC loading + normalization
- LoRA adapter attachment
- Training loop and loss function
- Experiment YAML configs

**Placeholder scan:** No TBDs, TODOs, or vague steps. All code is complete.

**Type consistency check:**
- `fetch_nwp_field` returns `NWPField` with `.data: xr.DataArray` — used by `regrid_to_mrms(source: xr.DataArray, ...)` in Task 5 ✓
- `regrid_to_mrms` returns `np.ndarray` — passed as `nwp_qpf: np.ndarray` to `compute_bias` in Task 6 ✓
- `compute_bias` returns `np.ndarray` — stored as `BiasCorrectSample.target` (np.ndarray) in Task 7 ✓
- `BiasDataset.__getitem__` returns `(torch.Tensor, torch.Tensor)` — matches standard PyTorch DataLoader expectations ✓
