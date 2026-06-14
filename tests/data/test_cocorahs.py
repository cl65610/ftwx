from datetime import date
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

    row = df[df["StationNumber"] == "MD-MG-100"].iloc[0]
    assert abs(row["precip_mm"] - 0.52 * 25.4) < 0.01


@patch("src.data.cocorahs.requests.get")
def test_fetch_cocorahs_drops_trace_precip(mock_get):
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
