# SPDX-License-Identifier: Apache-2.0
"""vLLM model-family plugin: Hy4 Flash (architecture-gated)."""

import logging

_registered = False


def register() -> None:
    global _registered
    if _registered:
        return
    _registered = True

    from vllm_hy4_flash._arch_gate import is_served_architecture

    if is_served_architecture(
        ("hy_v4_flash", "hy_v4_flash_vl"), ("HYV4Flash",)
    ) is not True:
        return

    vllm_logger = logging.getLogger("vllm")
    plugin_logger = logging.getLogger("vllm_hy4_flash")
    if not plugin_logger.handlers:
        plugin_logger.handlers = list(vllm_logger.handlers)
        plugin_logger.setLevel(vllm_logger.level)
        plugin_logger.propagate = False

    from vllm_hy4_flash.patch import apply

    apply()

