# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vLLM general plugin for ERNIE models.

``register()`` runs in every vLLM process, so it only registers each model
under ``models/``; model code is imported when an architecture resolves.
"""

import logging

_registered = False


def _install_mtp_validation_shim() -> None:
    """Provide the MTP completeness hook dropped by newer vLLM.

    vllm-ernie imports ``is_mtp_completeness_check_enabled`` from
    ``vllm.model_executor.model_loader.mtp_validation``. vLLM 0.35 removed
    that module, so register a stand-in that keeps the old env override and
    otherwise disables the check, matching upstream's current behaviour.
    """
    import importlib.util
    import os
    import sys
    import types

    name = "vllm.model_executor.model_loader.mtp_validation"
    if name in sys.modules:
        return
    if importlib.util.find_spec(name) is not None:
        return

    module = types.ModuleType(name)

    def is_mtp_completeness_check_enabled(*_args, **_kwargs) -> bool:
        return os.getenv("VLLM_MTP_COMPLETENESS_CHECK", "0") == "1"

    module.is_mtp_completeness_check_enabled = is_mtp_completeness_check_enabled
    sys.modules[name] = module


def register() -> None:
    global _registered
    if _registered:
        return
    _registered = True

    _install_mtp_validation_shim()

    # vLLM configures only the `vllm` logger; share its handlers so the
    # plugin's INFO logs are not dropped.
    vllm_logger = logging.getLogger("vllm")
    plugin_logger = logging.getLogger(__name__)
    if not plugin_logger.handlers:
        plugin_logger.handlers = list(vllm_logger.handlers)
        plugin_logger.setLevel(vllm_logger.level)
        plugin_logger.propagate = False

    from vllm_ernie.models import ernie5_5

    ernie5_5.register()


# Importing model code without calling ``register()`` (tests, tooling)
# still needs the shim in place.
_install_mtp_validation_shim()
