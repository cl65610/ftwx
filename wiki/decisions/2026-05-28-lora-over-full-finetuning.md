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
