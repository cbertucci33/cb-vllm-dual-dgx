# SPDX-License-Identifier: Apache-2.0
"""vLLM model-family plugin: Ling 3.2 Air (architecture-gated)."""

import logging

_registered = False


def register() -> None:
    global _registered
    if _registered:
        return
    _registered = True

    from vllm_ling_3_2_air._arch_gate import is_served_architecture

    if is_served_architecture(
        ("bailing_moe_v3", "bailing_moe_v3_vl"), ("BailingMoeV3",)
    ) is not True:
        return

    vllm_logger = logging.getLogger("vllm")
    plugin_logger = logging.getLogger("vllm_ling_3_2_air")
    if not plugin_logger.handlers:
        plugin_logger.handlers = list(vllm_logger.handlers)
        plugin_logger.setLevel(vllm_logger.level)
        plugin_logger.propagate = False

    from vllm_ling_3_2_air.patch import apply

    apply()

