"""Attention backend compatibility for CUDA and ROCm PyTorch.

VecShape uses [batch, sequence, heads, head_dim] tensors internally.
PyTorch SDPA expects [batch, heads, sequence, head_dim].
"""
from __future__ import annotations

import os

import torch
import torch.nn.functional as F

_BACKEND = os.environ.get("VECSHAPE_ATTENTION", "auto").strip().lower()
if _BACKEND not in {"auto", "sdpa", "flash"}:
    raise ValueError(
        "VECSHAPE_ATTENTION must be one of: auto, sdpa, flash "
        f"(received {_BACKEND!r})"
    )

try:
    from flash_attn import flash_attn_func as _flash_attn_func
except ImportError:
    _flash_attn_func = None


def get_attention_backend() -> str:
    """Return the backend selected for the current PyTorch runtime."""
    if _BACKEND == "sdpa":
        return "sdpa"
    # FlashAttention's standard package is a CUDA/NVIDIA dependency. ROCm uses
    # PyTorch's HIP-enabled SDPA path unless a dedicated backend is added later.
    is_rocm = getattr(torch.version, "hip", None) is not None
    if _BACKEND == "flash":
        if is_rocm:
            raise RuntimeError(
                "The flash backend is not enabled for ROCm. Use "
                "VECSHAPE_ATTENTION=sdpa."
            )
        if _flash_attn_func is None:
            raise RuntimeError(
                "VECSHAPE_ATTENTION=flash requires flash-attn to be installed."
            )
        return "flash"
    if not is_rocm and _flash_attn_func is not None:
        return "flash"
    return "sdpa"


def attention(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    """Apply attention and return [batch, sequence, heads, head_dim]."""
    backend = get_attention_backend()
    if backend == "flash":
        return _flash_attn_func(query, key, value)

    # SDPA computes in the native ROCm/CUDA PyTorch backend. Keep the
    # head/sequence transposes explicit so output layout matches FlashAttention.
    result = F.scaled_dot_product_attention(
        query.transpose(1, 2),
        key.transpose(1, 2),
        value.transpose(1, 2),
    )
    return result.transpose(1, 2).contiguous()
