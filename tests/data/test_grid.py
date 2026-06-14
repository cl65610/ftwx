import numpy as np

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
