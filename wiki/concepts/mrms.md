# MRMS (Multi-Radar/Multi-Sensor QPE)

**Last updated:** 2026-05-28

## Summary

MRMS is NOAA's national multi-sensor quantitative precipitation estimation (QPE)
system. It merges WSR-88D radar, rain gauges, satellite, and lightning data into
a single gridded precipitation product at ~1km resolution with 2-minute updates.
MRMS is the primary gridded ground truth in our training pipeline.

## Key Products

- **MRMS_MultiSensor_QPE_01H_Pass2** — 1-hour QPE, gauge-adjusted, highest quality.
  This is what we use as training truth.
- **MRMS_MultiSensor_QPE_24H_Pass2** — 24-hour accumulation.
- **Pass1 vs Pass2:** Pass2 products include gauge adjustment and are released with
  ~1 hour lag. Pass1 is near-real-time but less accurate. Always use Pass2 for
  training.

## Resolution and Coverage

- Horizontal: ~0.01° (~1km) over CONUS
- Temporal: 2-minute (raw), 1-hour accumulations for training
- Coverage: Full CONUS including the DMV area

## Data Access

- **Archive:** NCEI — `www.ncei.noaa.gov/products/radar/multi-radar-multi-sensor`
- **Near-real-time:** Iowa State IDD (requires registration)
- **Format:** netCDF or grib2

## Known Limitations

- Radar beam blockage in areas west of the Blue Ridge (Shenandoah Valley) can
  cause underestimation. Cross-check with CoCoRaHS gauges in those areas.
- Hail contamination can artificially inflate QPE totals during severe convection.
- Coverage thins at long ranges from radar sites.

## In This Project

MRMS 1-hour QPE is our primary training target grid. We align HRRR/NAM output to
the MRMS grid using `pyproj` + `xarray` regridding. The bias we learn is:
`target = MRMS_QPE - HRRR_QPF` (i.e., how much HRRR missed).

## Links / Sources

- [MRMS product description — NOAA](https://www.nssl.noaa.gov/projects/mrms/)
- [NCEI MRMS archive](https://www.ncei.noaa.gov/products/radar/multi-radar-multi-sensor)
