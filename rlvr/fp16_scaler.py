"""Stable FP16 loss-scaler setup for the single-GPU Day22 runner.

Qwen3.5-2B on the lab's T4/FP16 stack produces finite losses but overflows
LoRA gradients at Accelerate's default initial scale (65536).  A scale of one
was verified against the same DAPO objective, data, and optimizer: gradients
remained finite and the optimizer updated LoRA-B tensors.  This module changes
only Accelerate's *initial* GradScaler argument; it does not change any RL
objective, reward, dataset, or profile field.
"""

from __future__ import annotations

from typing import Any


FP16_INITIAL_LOSS_SCALE = 1.0
_PATCH_MARKER = "_day22_fp16_initial_scale_patch"


def install_accelerate_fp16_scaler_patch(accelerator_module: Any | None = None) -> bool:
    """Make newly-created Accelerate FP16 scalers start at a safe scale.

    The GPU runner imports :mod:`rlvr.profiles` before it constructs a TRL
    trainer.  Installing the wrapper at that point affects the subsequent
    ``Accelerator`` only.  Explicit caller-provided ``init_scale`` values are
    respected, and CPU-only environments without Accelerate remain unaffected.
    """
    if accelerator_module is None:
        try:
            from accelerate import accelerator as accelerator_module
        except ImportError:
            return False

    if getattr(accelerator_module, _PATCH_MARKER, False):
        return False

    original = accelerator_module.get_grad_scaler

    def get_grad_scaler(*args: Any, **kwargs: Any) -> Any:
        kwargs.setdefault("init_scale", FP16_INITIAL_LOSS_SCALE)
        return original(*args, **kwargs)

    accelerator_module.get_grad_scaler = get_grad_scaler
    setattr(accelerator_module, _PATCH_MARKER, True)
    return True
