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
