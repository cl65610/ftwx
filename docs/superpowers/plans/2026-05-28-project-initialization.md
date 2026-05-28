# Project Initialization Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Scaffold the ftwx project structure, Python environment, CLAUDE.md wiki schema, and seeded wiki concept pages so that subsequent development plans have a complete foundation.

**Architecture:** Create the directory structure defined in the design spec, configure a Python environment with the ML/data dependencies we'll need, write CLAUDE.md as both project instructions and wiki maintenance schema, and seed `wiki/concepts/` with a page per key concept (LoRA, Prithvi WxC, HRRR/NAM, MRMS, CoCoRaHS, QPE verification).

**Tech Stack:** Python 3.11+, uv (package manager), PyTorch (MPS backend), Hugging Face Transformers, PEFT (LoRA), herbie-data (NWP access), xarray, pytest

---

## File Map

**Create:**
- `pyproject.toml` — project metadata and dependencies
- `.python-version` — pin Python version
- `.gitignore` — exclude data/, experiments/, __pycache__, .venv
- `CLAUDE.md` — wiki schema + project instructions for Claude
- `src/__init__.py`
- `src/data/__init__.py`
- `src/models/__init__.py`
- `src/training/__init__.py`
- `src/eval/__init__.py`
- `tests/__init__.py`
- `tests/test_scaffold.py` — verifies project structure exists
- `wiki/concepts/lora.md`
- `wiki/concepts/prithvi-wxc.md`
- `wiki/concepts/hrrr-nam.md`
- `wiki/concepts/mrms.md`
- `wiki/concepts/cocorahs.md`
- `wiki/concepts/qpe-verification.md`
- `wiki/data/.keep`
- `wiki/experiments/.keep`
- `wiki/decisions/.keep`
- `data/raw/.keep`
- `data/processed/.keep`
- `configs/.keep`
- `notebooks/.keep`
- `experiments/.keep`

---

## Task 1: Python Environment

**Files:**
- Create: `pyproject.toml`
- Create: `.python-version`

- [ ] **Step 1: Install uv if not present**

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Expected: `uv` available at `~/.cargo/bin/uv` or `~/.local/bin/uv`. Verify: `uv --version`

- [ ] **Step 2: Write `pyproject.toml`**

```toml
[project]
name = "ftwx"
version = "0.1.0"
description = "Weather bias correction via LoRA fine-tuning of Prithvi WxC"
requires-python = ">=3.11"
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
]

[project.optional-dependencies]
dev = [
    "pytest>=8.0.0",
    "pytest-cov>=5.0.0",
    "ruff>=0.4.0",
]

[tool.ruff]
line-length = 100
target-version = "py311"

[tool.pytest.ini_options]
testpaths = ["tests"]
```

- [ ] **Step 3: Pin Python version**

```bash
echo "3.11" > .python-version
```

- [ ] **Step 4: Create virtual environment and install dependencies**

```bash
uv venv && uv pip install -e ".[dev]"
```

Expected output ends with: `Successfully installed ftwx-0.1.0 ...`

- [ ] **Step 5: Verify PyTorch MPS backend is available**

```bash
uv run python -c "import torch; print(torch.backends.mps.is_available())"
```

Expected: `True` (on Apple Silicon). If `False`, check that torch version ≥ 2.3 and macOS ≥ 12.3.

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml .python-version
git commit -m "chore: add Python environment with ML dependencies"
```

---

## Task 2: Directory Scaffold + .gitignore

**Files:**
- Create: `.gitignore`
- Create: all `.keep` files and `src/` package `__init__.py` files

- [ ] **Step 1: Create source package structure**

```bash
mkdir -p src/data src/models src/training src/eval tests
touch src/__init__.py src/data/__init__.py src/models/__init__.py src/training/__init__.py src/eval/__init__.py
touch tests/__init__.py
```

- [ ] **Step 2: Create data and experiment directories**

```bash
mkdir -p data/raw data/processed configs notebooks experiments
touch data/raw/.keep data/processed/.keep configs/.keep notebooks/.keep experiments/.keep
```

- [ ] **Step 3: Create wiki directory structure**

```bash
mkdir -p wiki/concepts wiki/data wiki/experiments wiki/decisions
touch wiki/data/.keep wiki/experiments/.keep wiki/decisions/.keep
```

- [ ] **Step 4: Write `.gitignore`**

```gitignore
# Python
__pycache__/
*.py[cod]
*.egg-info/
.venv/
dist/

# Data (can be large / re-downloadable)
data/raw/
data/processed/

# Experiment outputs and model checkpoints
experiments/

# Notebooks
.ipynb_checkpoints/

# macOS
.DS_Store

# Environment
.env
```

- [ ] **Step 5: Write scaffold verification test**

Create `tests/test_scaffold.py`:

```python
from pathlib import Path

ROOT = Path(__file__).parent.parent


def test_src_packages_exist():
    for pkg in ["data", "models", "training", "eval"]:
        assert (ROOT / "src" / pkg / "__init__.py").exists(), f"src/{pkg}/__init__.py missing"


def test_wiki_directories_exist():
    for d in ["concepts", "data", "experiments", "decisions"]:
        assert (ROOT / "wiki" / d).is_dir(), f"wiki/{d}/ missing"


def test_data_directories_exist():
    assert (ROOT / "data" / "raw").is_dir()
    assert (ROOT / "data" / "processed").is_dir()
```

- [ ] **Step 6: Run scaffold test**

```bash
uv run pytest tests/test_scaffold.py -v
```

Expected:
```
tests/test_scaffold.py::test_src_packages_exist PASSED
tests/test_scaffold.py::test_wiki_directories_exist PASSED
tests/test_scaffold.py::test_data_directories_exist PASSED
3 passed
```

- [ ] **Step 7: Commit**

```bash
git add src/ tests/ data/ configs/ notebooks/ experiments/ wiki/ .gitignore
git commit -m "chore: scaffold project directory structure"
```

---

## Task 3: CLAUDE.md

**Files:**
- Create: `CLAUDE.md`

CLAUDE.md serves two purposes: (1) instructions for Claude about this project, and (2) the wiki maintenance schema following Karpathy's LLM wiki pattern.

- [ ] **Step 1: Write `CLAUDE.md`**

```markdown
# ftwx — Claude Instructions & Wiki Schema

## Project Overview

ftwx fine-tunes Prithvi WxC (IBM/NASA, 2.3B params) using LoRA adapters to correct
regional precipitation biases in HRRR and NAM 3km NWP model output. Target region:
DMV (DC/Maryland/Virginia). Ground truth: MRMS QPE and CoCoRaHS gauges.

Goal: learn where HRRR/NAM overestimate or underestimate rainfall, especially for
extreme events (25mm/6hr, 50mm/24hr thresholds).

## Environment

- Python 3.11, managed with `uv`
- PyTorch with MPS backend (Apple Silicon, 24GB unified memory)
- Run tests: `uv run pytest`
- Lint: `uv run ruff check src/ tests/`

## Key Paths

- `src/data/` — data loaders and preprocessing
- `src/models/` — Prithvi WxC wrapper and LoRA adapter config
- `src/training/` — training loop and loss functions
- `src/eval/` — verification metrics (bias, CSI, FSS)
- `data/raw/` — immutable raw data (HRRR/NAM grib2, MRMS netcdf, CoCoRaHS csv)
- `data/processed/` — cached tensors and aligned grids
- `configs/` — YAML experiment configs
- `experiments/` — per-run outputs and checkpoints
- `wiki/` — living knowledge base (see Wiki Schema below)

## Coding Conventions

- Type hints on all function signatures
- No comments except for non-obvious invariants
- Tests live in `tests/` mirroring `src/` structure
- Experiment configs in `configs/<name>.yaml`, never hardcoded in source

## Wiki Schema

`wiki/` is a living knowledge base. Maintain it as follows:

### When to update

- **After learning something new** about a data source, model behavior, or tool: update or
  create the relevant page in `wiki/data/` or `wiki/concepts/`
- **After each experiment run**: write a summary to `wiki/experiments/<run-id>.md`
  with config, metrics, and key takeaways
- **After an architecture decision**: write to `wiki/decisions/YYYY-MM-DD-<topic>.md`
  with the decision and rationale

### Page template

```
# [Topic]

**Last updated:** YYYY-MM-DD

## Summary
One paragraph.

## Key details
Bullet points or sub-sections as needed.

## Links / Sources
- [Title](url)
```

### Lint cadence

At the start of a new session on this project, quickly scan `wiki/` for:
- Pages that contradict current code or configs
- Experiment pages missing metrics
- Decisions that were made but not yet documented

Fix any issues before starting new work.

### What NOT to put in the wiki

- Code patterns or architecture (read the source)
- Git history (use `git log`)
- In-progress task lists (use the conversation or a plan doc)
```

- [ ] **Step 2: Commit**

```bash
git add CLAUDE.md
git commit -m "docs: add CLAUDE.md with wiki schema and project instructions"
```

---

## Task 4: Wiki — LoRA Concept Page

**Files:**
- Create: `wiki/concepts/lora.md`

- [ ] **Step 1: Write `wiki/concepts/lora.md`**

```markdown
# LoRA (Low-Rank Adaptation)

**Last updated:** 2026-05-28

## Summary

LoRA freezes a pretrained model's weights and injects trainable low-rank decomposition
matrices into attention layers. For a weight matrix W ∈ R^{d×k}, the update is
represented as ΔW = BA where B ∈ R^{d×r} and A ∈ R^{r×k}, with rank r << min(d,k).
Only A and B are trained. This reduces trainable parameters by orders of magnitude
while preserving most of the pretrained model's capability.

## Key Hyperparameters

- **rank (r):** Dimensionality of the low-rank matrices. Higher rank = more capacity
  but more memory. Start at 8, compare 16 and 32.
- **alpha:** Scaling factor applied to ΔW. Conventionally set to 2× rank. Controls
  how much the adapter affects the output relative to the frozen weights.
- **target_modules:** Which weight matrices to adapt. For transformer attention:
  typically query (`q_proj`) and value (`v_proj`) projections. Can also include
  `k_proj`, `o_proj`, or feed-forward layers.
- **dropout:** Applied to LoRA layers during training. 0.05 is a reasonable default.

## Memory Profile (Prithvi WxC 2.3B on 24GB Apple Silicon)

- Backbone in bfloat16: ~4.6GB
- LoRA adapters (rank 8, q+v): ~10–50M params ≈ ~0.1–0.2GB
- Gradients + optimizer state for adapters only: ~0.4–0.8GB
- Activations (batch size 1–2 + gradient checkpointing): ~4–8GB
- Total estimated: 10–14GB — fits on 24GB unified memory

## In This Project

We use Hugging Face PEFT library to attach LoRA adapters to Prithvi WxC attention
layers. Config lives in `src/models/lora_config.py`. The backbone is loaded in
bfloat16 and frozen; only adapter weights are passed to the optimizer.

## Links / Sources

- [LoRA paper — Hu et al. 2021](https://arxiv.org/abs/2106.09685)
- [Hugging Face PEFT docs](https://huggingface.co/docs/peft/conceptual_guides/lora)
- [Sebastian Raschka — Finetuning LLMs blog series](https://magazine.sebastianraschka.com/p/practical-tips-for-finetuning-llms)
- [The Illustrated Transformer — Jay Alammar](https://jalammar.github.io/illustrated-transformer/)
```

- [ ] **Step 2: Commit**

```bash
git add wiki/concepts/lora.md
git commit -m "docs(wiki): add LoRA concept page"
```

---

## Task 5: Wiki — Prithvi WxC Concept Page

**Files:**
- Create: `wiki/concepts/prithvi-wxc.md`

- [ ] **Step 1: Write `wiki/concepts/prithvi-wxc.md`**

```markdown
# Prithvi WxC

**Last updated:** 2026-05-28

## Summary

Prithvi WxC is a 2.3-billion-parameter weather and climate foundation model developed
by IBM and NASA. It was trained on MERRA-2 reanalysis data (160 atmospheric variables,
1980–present, 0.625°×0.5° horizontal resolution, 3-hour temporal resolution) and is
designed to be fine-tuned for downstream weather and climate tasks. It uses a
transformer architecture with masked autoencoder pretraining.

## Architecture

- Transformer encoder with spatiotemporal patches
- Input: multi-level atmospheric fields (pressure, temperature, humidity, wind, etc.)
- Trained with masked reconstruction (MAE-style pretraining)
- Designed for fine-tuning: attention layers are LoRA-compatible

## Why This Model for Bias Correction

Prithvi WxC already understands atmospheric dynamics at a deep level from MERRA-2
pretraining. When we attach LoRA adapters and fine-tune on NWP bias (HRRR/NAM minus
MRMS), we're teaching the model *regional correction patterns* on top of a foundation
that already knows what drives precipitation. This is more efficient than training a
bias correction model from scratch.

## Access

- Hugging Face: `ibm-nasa-geospatial/Prithvi-WxC-1.0-2300M`
- Load with: `AutoModel.from_pretrained("ibm-nasa-geospatial/Prithvi-WxC-1.0-2300M")`
- License: Apache 2.0

## Gotchas

- Input preprocessing must match MERRA-2 normalization statistics (mean/std per
  variable). The model repo includes these. Using raw HRRR fields directly without
  normalization will produce garbage outputs.
- The model expects specific variable ordering. Document this when we integrate it
  in `src/models/`.

## Links / Sources

- [Prithvi WxC paper — arXiv 2409.13598](https://arxiv.org/abs/2409.13598)
  *(verify this ID when accessing — confirm before citing)*
- [Hugging Face model card](https://huggingface.co/ibm-nasa-geospatial/Prithvi-WxC-1.0-2300M)
- [NASA-IMPACT GitHub](https://github.com/NASA-IMPACT/Prithvi-WxC)
```

- [ ] **Step 2: Commit**

```bash
git add wiki/concepts/prithvi-wxc.md
git commit -m "docs(wiki): add Prithvi WxC concept page"
```

---

## Task 6: Wiki — HRRR/NAM Concept Page

**Files:**
- Create: `wiki/concepts/hrrr-nam.md`

- [ ] **Step 1: Write `wiki/concepts/hrrr-nam.md`**

```markdown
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
```

- [ ] **Step 2: Commit**

```bash
git add wiki/concepts/hrrr-nam.md
git commit -m "docs(wiki): add HRRR/NAM concept page"
```

---

## Task 7: Wiki — MRMS Concept Page

**Files:**
- Create: `wiki/concepts/mrms.md`

- [ ] **Step 1: Write `wiki/concepts/mrms.md`**

```markdown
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
```

- [ ] **Step 2: Commit**

```bash
git add wiki/concepts/mrms.md
git commit -m "docs(wiki): add MRMS concept page"
```

---

## Task 8: Wiki — CoCoRaHS Concept Page

**Files:**
- Create: `wiki/concepts/cocorahs.md`

- [ ] **Step 1: Write `wiki/concepts/cocorahs.md`**

```markdown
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
```

- [ ] **Step 2: Commit**

```bash
git add wiki/concepts/cocorahs.md
git commit -m "docs(wiki): add CoCoRaHS concept page"
```

---

## Task 9: Wiki — QPE Verification Metrics Concept Page

**Files:**
- Create: `wiki/concepts/qpe-verification.md`

- [ ] **Step 1: Write `wiki/concepts/qpe-verification.md`**

```markdown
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
```

- [ ] **Step 2: Commit**

```bash
git add wiki/concepts/qpe-verification.md
git commit -m "docs(wiki): add QPE verification metrics concept page"
```

---

## Task 10: Wiki — Initial Architecture Decision

**Files:**
- Create: `wiki/decisions/2026-05-28-lora-over-full-finetuning.md`

- [ ] **Step 1: Write the decision record**

```markdown
# Decision: LoRA over Full Fine-tuning

**Date:** 2026-05-28  
**Status:** Decided

## Decision

Use LoRA (rank 8, q+v projections) to adapt Prithvi WxC rather than full fine-tuning.

## Context

Hardware: MacBook Pro, 24GB Apple Silicon unified memory. Prithvi WxC is 2.3B params.
Full fine-tuning in bfloat16 requires ~4.6GB weights + ~9GB for gradients and Adam
optimizer state = ~14GB before activations. With typical batch sizes and activation
memory, this would push past 24GB.

## Rationale

LoRA trains only the low-rank adapter matrices (~10–50M params vs 2.3B), reducing
optimizer state from ~9GB to ~0.1–0.2GB. This fits comfortably in 24GB with
gradient checkpointing and batch size 1–2.

Secondary reason: LoRA is reversible. The original backbone weights are untouched,
so we can swap adapter sets to compare different training configurations (MRMS-only
vs CoCoRaHS-adjusted vs combined) without re-downloading the 2.3B backbone.

## Trade-offs

The adapter may not capture correction patterns that require backbone-level feature
changes. If results plateau, next step is to unfreeze later transformer blocks
(Option B from design: frozen backbone + trainable head) or expand LoRA to more
target modules (k_proj, o_proj, FFN layers).
```

- [ ] **Step 2: Commit**

```bash
git add wiki/decisions/2026-05-28-lora-over-full-finetuning.md
git commit -m "docs(wiki): add architecture decision record for LoRA approach"
```

---

## Self-Review Checklist

**Spec coverage:**
- [x] Project superstructure → Tasks 1–2
- [x] CLAUDE.md + wiki schema → Task 3
- [x] Seeded concept pages (LoRA, Prithvi WxC, HRRR/NAM, MRMS, CoCoRaHS, QPE metrics) → Tasks 4–9
- [x] Python environment with correct ML dependencies → Task 1
- [x] Architecture decision documented → Task 10

**What this plan does NOT cover (separate plans):**
- Data pipeline: HRRR/NAM download, MRMS ingestion, CoCoRaHS API, grid alignment
- Model setup: Prithvi WxC loading, LoRA adapter attachment, normalization
- Training loop: loss function, training step, checkpointing, experiment configs
- Evaluation: metrics computation, experiment logging, case studies

---

*Next plans: `2026-05-28-data-pipeline.md`, `2026-05-28-model-setup.md`, `2026-05-28-training.md`*
