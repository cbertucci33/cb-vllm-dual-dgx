# SPDX-License-Identifier: Apache-2.0
"""Correct merged EXL3 projections whose shard mix vllm_exl3 cannot build."""

import logging

__all__ = ["register", "patch_attention_module"]

_registered = False


def register() -> None:
    """vLLM general-plugin entry point (runs in every process)."""
    global _registered
    if _registered:
        return
    _registered = True

    # vLLM configures only the `vllm` logger. Without this the plugin's own
    # INFO lines go to a handler-less logger and vanish, which makes the
    # loader diagnostics invisible.
    vllm_logger = logging.getLogger("vllm")
    plugin_logger = logging.getLogger("vllm_glm5next_fix")
    if not plugin_logger.handlers:
        plugin_logger.handlers = list(vllm_logger.handlers)
        plugin_logger.setLevel(vllm_logger.level)
        plugin_logger.propagate = False

    from vllm_glm5next_fix._arch_gate import is_served_architecture

    if is_served_architecture(
        ("glm5_next", "glm5_next_text", "glm5next"), ("Glm5Next",)
    ) is not True:
        return

    try:
        import vllm.models.glm5next.common.kda as kda
    except ImportError:  # model absent from this build
        return

    from vllm_glm5next_fix.patch import patch_attention_module

    patch_attention_module(kda)
