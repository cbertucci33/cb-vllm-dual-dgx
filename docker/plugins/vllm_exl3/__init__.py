# SPDX-License-Identifier: Apache-2.0
"""vLLM general-plugin entry point for the EXL3 quantization method."""

from __future__ import annotations

import logging

__all__ = ["register"]

_registered = False


def register() -> None:
    """Run the EXL3 plugin registration in every process."""
    global _registered
    if _registered:
        return
    _registered = True

    vllm_logger = logging.getLogger("vllm")
    plugin_logger = logging.getLogger("vllm.vllm_exl3")
    if not plugin_logger.handlers:
        plugin_logger.handlers = list(vllm_logger.handlers)
        plugin_logger.setLevel(vllm_logger.level)
        plugin_logger.propagate = False

    # Importing exl3 registers the ``exl3`` quantization method and its
    # loader/kernel hooks with vLLM.
    import vllm_exl3.exl3  # noqa: F401

    from vllm_exl3.compat import install as _install_compat

    _install_compat()
