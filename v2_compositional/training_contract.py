"""Shared, auditable training rules for architecture comparisons.

Keep the optimiser schedule out of individual architecture scripts.  A
comparison is only interpretable when every candidate consumes the same
training budget and follows the same learning-rate curve.
"""
from __future__ import annotations

import math


def cosine_with_warmup(step: int, total_steps: int, peak_lr: float,
                       warmup_steps: int) -> float:
    """Linear warmup followed by a cosine decay over the remaining budget.

    ``step=0`` deliberately uses a small non-zero rate, matching the usual
    AdamW training convention and avoiding a no-op first update.
    """
    total_steps = max(1, int(total_steps))
    warmup_steps = min(max(0, int(warmup_steps)), total_steps - 1)
    if warmup_steps and step < warmup_steps:
        return peak_lr * float(step + 1) / float(warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return peak_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))


def comparison_contract(total_steps: int, peak_lr: float, warmup_steps: int,
                        betas: tuple[float, float], bf16: bool,
                        clip_grad_norm: float, aux_loss: bool) -> dict:
    """Serializable record attached to every new result file."""
    return {
        "schedule": "linear_warmup_then_cosine_to_10pct",
        "total_steps": int(total_steps),
        "peak_lr": float(peak_lr),
        "warmup_steps": int(warmup_steps),
        "adamw_betas": list(betas),
        "bf16": bool(bf16),
        "global_grad_clip_norm": float(clip_grad_norm),
        "auxiliary_loss_enabled": bool(aux_loss),
    }
