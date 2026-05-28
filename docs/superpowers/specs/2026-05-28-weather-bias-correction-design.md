# Design: ftwx — Weather Bias Correction via LoRA Fine-tuning

**Date:** 2026-05-28  
**Status:** Approved

---

## Problem Statement

HRRR and NAM 3km operational forecasts exhibit regional biases in precipitation estimates, particularly for extreme events. The goal is to build a system that learns these biases from observed data and corrects them, starting with the DMV region with a generalizable architecture.

---

## Approach

**Option A (selected): LoRA fine-tuning of Prithvi WxC**

Freeze the Prithvi WxC 2.3B backbone, attach low-rank adapters (LoRA) to attention layers, and train only those adapters. On 24GB Apple Silicon (unified memory) with bfloat16 + gradient checkpointing + small batch sizes. Training data source (MRMS vs. CoCoRaHS vs. combination) is treated as an experimental variable.

---

## Project Superstructure

```
ftwx/
├── wiki/
│   ├── concepts/           # Background knowledge pages (seeded at init)
│   ├── data/               # Data sources, formats, known quirks
│   ├── experiments/        # Per-experiment logs, results, learnings
│   └── decisions/          # Architecture decisions and rationale
├── data/
│   ├── raw/                # Immutable: HRRR/NAM outputs, MRMS, CoCoRaHS
│   └── processed/          # Cached tensors, normalized grids
├── src/
│   ├── data/               # Loaders, preprocessing, grid alignment
│   ├── models/             # LoRA adapter config, Prithvi WxC wrapper
│   ├── training/           # Training loop, loss functions, checkpointing
│   └── eval/               # Evaluation metrics
├── configs/                # YAML experiment configs
├── notebooks/              # Exploration, visualization
├── experiments/            # Outputs, checkpoints, per-run artifacts
├── CLAUDE.md               # Wiki schema + project instructions
└── README.md
```

---

## LLM Wiki

Follows Karpathy's LLM wiki pattern. `wiki/` is a living knowledge base maintained by Claude across sessions. Key behaviors defined in CLAUDE.md:

- New learnings about data sources, model behavior, or experimental results get written to the relevant wiki page, not left only in conversation history
- `wiki/decisions/` captures the *why* behind choices (e.g., LoRA rank selection, data source preference)
- `wiki/experiments/` tracks each training run with config, key metrics, and takeaways
- Wiki pages are updated incrementally — ingest, query, lint cycle per Karpathy's pattern

### Seeded concept pages (created at project init)

| Page | Content |
|---|---|
| `wiki/concepts/lora.md` | LoRA mechanism, rank/alpha params, PEFT library; links to Hu et al. 2021 (arXiv 2106.09685) and Raschka blog |
| `wiki/concepts/prithvi-wxc.md` | Architecture overview, training data (MERRA-2), fine-tuning design; links to arXiv 2409.13598 |
| `wiki/concepts/hrrr-nam.md` | Model specs, resolution, known biases, data access (NOMADS, AWS S3) |
| `wiki/concepts/mrms.md` | Multi-Radar/Multi-Sensor QPE, resolution (~1km), access via NCEI |
| `wiki/concepts/cocorahs.md` | Volunteer gauge network, DMV density, API access, use as ground truth QC |
| `wiki/concepts/qpe-verification.md` | Standard metrics: bias, CSI, FSS, ETS for extreme precip verification |

---

## Data

### Sources

| Source | Role | Resolution | Access |
|---|---|---|---|
| HRRR/NAM 3km | Model input features | 3km, hourly | NOMADS, AWS S3 |
| MRMS QPE | Training truth (gridded) | ~1km, 2-min | NCEI, Iowa State IDD |
| CoCoRaHS | Training truth QC (point) | Station, daily | CoCoRaHS API |

### Experimental variable: truth source
Three configurations to compare:
- Config A: MRMS only
- Config B: CoCoRaHS gauge-adjusted
- Config C: MRMS + CoCoRaHS combined (QC-merged)

### Geographic scope
- **Phase 1:** DMV bounding box (~36.5°–40°N, 79°–75°W)
- **Phase 2:** Generalizable via geographic embeddings, extendable to other regions

---

## Model Architecture

**Backbone:** Prithvi WxC 2.3B (IBM/NASA, Hugging Face: `ibm-nasa-geospatial/Prithvi-WxC-1.0-2300M`)

**Adaptation:** LoRA applied to attention projection layers
- Target modules: query and value projections (standard starting point)
- Rank r: 8 (start), compare against 16 and 32
- Alpha: 2× rank (standard)
- Dropout: 0.05

**Output head:** Linear projection from Prithvi WxC embedding space to bias-correction field (same grid as HRRR input)

**Memory strategy for Apple Silicon (24GB unified):**
- bfloat16 weights
- Gradient checkpointing enabled
- Batch size 1–2 with gradient accumulation
- PyTorch MPS backend

---

## Training

**Loss function:** Combination of MSE + frequency-weighted term for extreme events (top decile precip gets higher weight). Framing: predict bias (NWP minus observed), not raw QPE.

**Evaluation metrics:**
- Mean bias (mm)
- Critical Success Index (CSI) at extreme precip thresholds (25mm/6hr, 50mm/24hr)
- Fractions Skill Score (FSS) for spatial accuracy
- Per-event case studies on notable DMV extreme events

**Experiment tracking:** Each run logged to `experiments/<run-id>/` with config snapshot, training curves, and eval summary written to `wiki/experiments/<run-id>.md`

---

## CLAUDE.md

Serves dual purpose:
1. Project instructions for Claude: environment, data paths, conventions, how to run training
2. Wiki maintenance schema: when and how to update wiki pages, lint cadence, page templates

---

## Out of Scope (for now)

- Downscaling (below HRRR 3km resolution)
- Real-time inference pipeline
- Regions outside DMV until Phase 2
- Full fine-tuning (non-LoRA) — memory budget doesn't support it
