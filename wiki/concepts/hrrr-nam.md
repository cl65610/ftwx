# HRRR and NAM 3km

**Last updated:** 2026-05-28

## Summary

HRRR (High-Resolution Rapid Refresh) and NAM (North American Mesoscale) 3km are
operational NWP models run by NOAA. They are the models we are bias-correcting.
Their precipitation output is the *input* to our fine-tuned model; observed QPE
(MRMS, CoCoRaHS) is the training target.

## HRRR

- **Resolution:** 3km CONUS
- **Update cycle:** Hourly
- **Forecast length:** 18 hours (48 hours for 00/06/12/18Z runs)
- **Known biases (DMV area):**
  - Overestimates convective precipitation in summer months
  - Underestimates orographic enhancement near the Blue Ridge
  - Convective initiation timing often off by 1–3 hours
  - Bay-breeze convergence effects near Chesapeake not always resolved

## NAM 3km

- **Resolution:** 3km nested grid over CONUS (CONUS Nest)
- **Update cycle:** 4x daily (00/06/12/18Z)
- **Forecast length:** 60 hours
- **Known biases:** Similar to HRRR; tends to be wetter in the Mid-Atlantic in winter
  nor'easter setups

## Data Access

- **Real-time (last 2 days):** NOAA NOMADS — `nomads.ncep.noaa.gov`
- **Archive:** AWS S3 — `s3://noaa-hrrr-bdp-pds/` (HRRR), `s3://noaa-nam-pds/` (NAM)
- **Python access:** `herbie-data` library wraps both seamlessly

  ```python
  from herbie import Herbie
  H = Herbie("2024-07-15 18:00", model="hrrr", product="sfc", fxx=6)
  ds = H.xarray("APCP")  # accumulated precipitation
  ```

## Key Variables for Bias Correction

- `APCP` — Accumulated Precipitation (primary target)
- `REFC` — Composite Reflectivity (proxy for convective activity)
- `CAPE` — Convective Available Potential Energy (instability)
- `CIN` — Convective Inhibition
- `PWAT` — Precipitable Water
- `TMP:2 m` — 2m Temperature
- `DPT:2 m` — 2m Dewpoint

## Links / Sources

- [HRRR model description — NOAA](https://rapidrefresh.noaa.gov/hrrr/)
- [NAM model description — NOAA](https://www.emc.ncep.noaa.gov/emc/pages/numerical_forecast_systems/nam.php)
- [herbie-data docs](https://herbie.readthedocs.io/)
- [AWS HRRR archive](https://registry.opendata.aws/noaa-hrrr-pds/)
