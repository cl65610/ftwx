# CoCoRaHS

**Last updated:** 2026-05-28

## Summary

CoCoRaHS (Community Collaborative Rain, Hail and Snow Network) is a volunteer-based
citizen science precipitation observation network. Observers use standardized 4-inch
rain gauges and report daily totals (typically 7am local). The DMV area has unusually
dense coverage, making it valuable for quality-controlling gridded QPE and verifying
extreme event totals.

## Why Use Alongside MRMS

MRMS is our primary gridded truth, but gauge point observations from CoCoRaHS serve
two purposes:
1. **QC check:** Large disagreements between MRMS and CoCoRaHS in an area often
   indicate radar artifacts (beam blockage, hail contamination). Flag these in training
   data preprocessing.
2. **Extreme event verification:** During high-impact events (flash floods, etc.),
   CoCoRaHS reports capture local maxima that radar may smear or underestimate.

## Data Access

- **Web portal:** `www.cocorahs.org/data/`
- **API:** `data.cocorahs.org/` — returns CSV with station ID, lat/lon, date, precip (inches)

  Example URL pattern (verify current API):
  `https://data.cocorahs.org/cocorahs/export/exportreports.aspx?ReportType=Daily&...`

- **Python:** No official SDK; use `requests` + `pandas` to pull CSV

## Coverage in DMV

The MD/DC/VA tri-state area typically has 200–400 active reporters. Highest density
in suburban areas (Montgomery County MD, Fairfax County VA). Sparser in the Blue
Ridge foothills — exactly where radar coverage is weakest.

## Limitations

- Daily totals only (no sub-daily resolution unless using hail/special reports)
- Observer timing varies (nominally 7am but not enforced)
- Quality varies by observer; outlier detection needed before use as training target

## In This Project

CoCoRaHS is used as a secondary truth for QC, not as the primary gridded target.
In the Config C (combined) training run, we use CoCoRaHS to flag and down-weight
MRMS grid cells with likely radar artifacts before training.

## Links / Sources

- [CoCoRaHS website](https://www.cocorahs.org/)
- [Data portal](https://www.cocorahs.org/data/)
