# SPDX-License-Identifier: Apache-2.0
"""Ling PLE graft: NVFP4 n-gram embedding, plain-torch PLE layer, state."""

from __future__ import annotations

from typing import Any

import torch

from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
)

DEFAULT_PLE_ROOT = "/models/qwen38-ple-nvfp4"


def engram_config(hf_config: Any) -> dict | None:
    """Return the model's 'engram' block, or None when the graft is absent."""
    block = getattr(hf_config, "engram", None)
    if block is None:
        return None
    if not isinstance(block, dict):
        raise TypeError(f"'engram' config must be a mapping, got {type(block).__name__}")
    return block


def engram_from_model_config(model_config: Any) -> dict | None:
    """Find the engram block wherever the checkpoint puts it.

    A vision-language checkpoint keeps the block on the outer config while the
    text model is built from its text_config, so both holders are consulted.
    """
    if model_config is None:
        return None
    for holder in ("hf_config", "hf_text_config"):
        cfg = getattr(model_config, holder, None)
        if cfg is None:
            continue
        block = engram_config(cfg)
        if block is not None:
            return block
    return None


def resolve_engram_paths(block: dict) -> tuple[str, str]:
    root = block.get("root", DEFAULT_PLE_ROOT)
    table_dir = block.get("table_path", f"{root}/ple_nvfp4")
    shell_dir = block.get("shell_path", f"{root}/shell")
    return table_dir, shell_dir


def engram_conv_params(block: dict) -> tuple[int, int]:
    """Donor short-conv kernel and dilation shared by the layer and its spec."""
    kernel = int(block.get("conv_kernel_size", 4))
    dilation = int(block.get("conv_dilation", 3))
    if kernel < 1 or dilation < 1:
        raise ValueError(
            f"engram conv params must be positive, got kernel={kernel} "
            f"dilation={dilation}"
        )
    return kernel, dilation


def engram_state_shape(vllm_config: Any, block: dict) -> tuple[tuple[int, ...]]:
    """Paged conv-state shape the runner must reserve for the PLE layer."""
    kernel, dilation = engram_conv_params(block)
    state_len = (kernel - 1) * dilation
    return MambaStateShapeCalculator.short_conv_state_shape(
        tp_world_size=1,
        intermediate_size=int(vllm_config.model_config.hf_text_config.hidden_size),
        conv_kernel=state_len + 1,
        num_spec=int(vllm_config.num_speculative_tokens),
    )


def engram_state_dtype(vllm_config: Any) -> tuple[torch.dtype, ...]:
    return MambaStateDtypeCalculator.short_conv_state_dtype(
        vllm_config.model_config.dtype,
        vllm_config.cache_config.mamba_cache_dtype,
    )


from .disk_rows import PleDiskRows  # noqa: E402
from .embedding import PLEEmbedding  # noqa: E402
from .ple_layer import PLELayer  # noqa: E402
from .model_state import BailingPLEModelState  # noqa: E402

__all__ = [
    "BailingPLEModelState",
    "PLEEmbedding",
    "PLELayer",
    "PleDiskRows",
    "engram_config",
    "engram_conv_params",
    "engram_from_model_config",
    "engram_state_dtype",
    "engram_state_shape",
    "resolve_engram_paths",
]

