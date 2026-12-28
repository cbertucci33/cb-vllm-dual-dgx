# SPDX-License-Identifier: Apache-2.0
"""vLLM general plugin for Mistral 5 on our 0.35 fork.

The model code lives in this package (vendored from upstream vLLM main at
d813496fe5) and the hooks it needs in vLLM core are installed at import time
by ``patches.apply_patches``. No vLLM core file is modified.
"""

import logging

__all__ = ["register"]

_registered = False


def register() -> None:
    """General-plugin entry point; runs in every process."""
    global _registered
    if _registered:
        return
    _registered = True

    vllm_logger = logging.getLogger("vllm")
    plugin_logger = logging.getLogger("vllm_mistral5")
    if not plugin_logger.handlers:
        plugin_logger.handlers = list(vllm_logger.handlers)
        plugin_logger.setLevel(vllm_logger.level)
        plugin_logger.propagate = False

    from vllm_mistral5._arch_gate import is_served_architecture
    from vllm_mistral5.pack_config import _PACK_MODEL_TYPE, _PACK_TEXT_MODEL_TYPE

    if is_served_architecture(
        ("mistral5", "mistral5_mtp", _PACK_MODEL_TYPE, _PACK_TEXT_MODEL_TYPE),
        ("Mistral5",),
    ) is not True:
        return

    from vllm_mistral5.patches import apply_patches

    apply_patches()
