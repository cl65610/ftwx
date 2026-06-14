# QPE Verification Metrics

**Last updated:** 2026-05-28

## Summary

Standard metrics for evaluating precipitation forecast skill, used throughout our
evaluation pipeline in `src/eval/`. All metrics are computed at multiple thresholds
(e.g., 1mm, 10mm, 25mm, 50mm) to assess performance across the full distribution,
especially at extreme values.

## Continuous Metrics

### Mean Bias
`bias = mean(forecast - observed)`
Positive = model wet bias. Negative = dry bias.
Computed over the full domain and for grid cells exceeding each threshold.

### RMSE
`rmse = sqrt(mean((forecast - observed)^2))`
Sensitive to large errors; useful for extreme event assessment.

## Categorical Metrics (at threshold T)

For each threshold T, classify grid cells as:
- **Hit:** forecast ≥ T and observed ≥ T
- **Miss:** forecast < T and observed ≥ T
- **False alarm:** forecast ≥ T and observed < T
- **Correct negative:** both < T

### Probability of Detection (POD)
`POD = hits / (hits + misses)`
Ranges 0–1; higher is better. "Did the model catch the event?"

### False Alarm Ratio (FAR)
`FAR = false_alarms / (hits + false_alarms)`
Ranges 0–1; lower is better. "When it forecast rain, was it right?"

### Critical Success Index (CSI)
`CSI = hits / (hits + misses + false_alarms)`
Ranges 0–1; higher is better. Penalizes both misses and false alarms.
Primary skill metric in this project.

### Equitable Threat Score (ETS)
`ETS = (hits - hits_random) / (hits + misses + false_alarms - hits_random)`
where `hits_random = (hits + misses)(hits + false_alarms) / total`
Accounts for random chance; ranges -1/3 to 1.

## Spatial Metric

### Fractions Skill Score (FSS)
Measures spatial skill at scale S (neighborhood size in km):
`FSS(S) = 1 - MSE(S) / MSE_ref(S)`
where MSE(S) is mean squared error of fraction fields smoothed at scale S, and
MSE_ref uses the sum of squared fractions as reference.

FSS > 0.5 is generally considered "skillful." Useful because precipitation has
spatial structure — a forecast shifted 5km is still useful.

In this project: compute FSS at scales 5km, 10km, 25km, 50km for each threshold.

## In This Project

Computed in `src/eval/metrics.py`. Applied to:
1. Baseline: raw HRRR/NAM vs MRMS (quantify the bias we're correcting)
2. Post-correction: bias-corrected output vs MRMS
3. Extreme events: subset to events exceeding 25mm/6hr or 50mm/24hr in DMV

Key thresholds: 1mm (trace), 5mm (light), 10mm (moderate), 25mm (heavy), 50mm (extreme)

## Links / Sources

- [WMO Forecast Verification Methods (free PDF)](https://www.wmo.int/pages/prog/arep/wwrp/new/documents/WWRP2012_1_Forecast_Verification.pdf)
- [NCAR Verification tutorial](https://ral.ucar.edu/projects/verification)
