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
