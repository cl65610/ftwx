from __future__ import annotations

from datetime import date
from io import StringIO

import pandas as pd
import requests

DMV_STATES = "MD,VA,DC"

_EXPORT_URL = "https://data.cocorahs.org/cocorahs/export/exportreports.aspx"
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

    available = [c for c in _KEEP_COLS if c in df.columns]
    df = df[available].copy()

    df["TotalPrecipAmt"] = pd.to_numeric(df["TotalPrecipAmt"], errors="coerce")
    df["precip_mm"] = df["TotalPrecipAmt"] * 25.4
    df["ObservationDate"] = pd.to_datetime(df["ObservationDate"], errors="coerce")

    return df.dropna(subset=["Latitude", "Longitude", "precip_mm"]).reset_index(drop=True)
