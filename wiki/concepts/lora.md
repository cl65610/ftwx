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
