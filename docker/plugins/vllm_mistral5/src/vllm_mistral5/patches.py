# SPDX-License-Identifier: Apache-2.0
"""Runtime hooks that teach vLLM 0.35 about Mistral 5 without editing core.

Each hook either uses vLLM's public registration API or wraps a core lookup so
the Mistral 5 classes and quantization methods resolve to this package.  Paths
that are only type annotations or docstrings upstream (QuantizationMethods
literal, MTPModelTypes literal, KernelConfig docstring) need no runtime patch.
"""

import logging

logger = logging.getLogger("vllm_mistral5")

_APPLIED = False

_MODEL_MODULE = "vllm_mistral5.models.mistral5"
_MODEL_ARCHITECTURES = (
    ("Mistral5ForCausalLM", "Mistral5ForCausalLM"),
    ("Mistral5ForConditionalGeneration", "Mistral5ForConditionalGeneration"),
    ("Mistral5MTP", "Mistral5MTP"),
)


def _patch_model_registry() -> None:
    from vllm import ModelRegistry

    supported = set(ModelRegistry.get_supported_archs())
    for arch, cls_name in _MODEL_ARCHITECTURES:
        if arch not in supported:
            ModelRegistry.register_model(arch, f"{_MODEL_MODULE}:{cls_name}")


def _patch_quantization() -> None:
    import vllm.model_executor.layers.quantization as q

    if "mistral5" in q.QUANTIZATION_METHODS:
        return
    from vllm_mistral5.models.mistral5.quant_config import Mistral5QuantConfig

    q.register_quantization_config("mistral5")(Mistral5QuantConfig)


def _patch_deep_gemm_support() -> None:
    """Allow SM121 DeepGEMM in the Mistral 5 indexer; keep env/JIT checks."""
    import functools

    from vllm.platforms import current_platform
    from vllm_mistral5.models.mistral5.nvidia import indexer as indexer_mod

    if getattr(indexer_mod, "_mistral5_deep_gemm_unlocked", False):
        return

    from vllm.utils import deep_gemm as dg

    @functools.cache
    def is_deep_gemm_supported() -> bool:
        arch_ok = bool(current_platform.support_deep_gemm()) or (
            current_platform.is_device_capability(121)
        )
        if not (arch_ok and dg.envs.VLLM_USE_DEEP_GEMM and dg.has_deep_gemm()):
            return False
        nvcc = dg._deep_gemm_nvcc_path()
        if nvcc is None:
            return False
        version = dg._nvcc_version(nvcc)
        return not (version is not None and version < (12, 9))

    indexer_mod.is_deep_gemm_supported = is_deep_gemm_supported
    indexer_mod._mistral5_deep_gemm_unlocked = True


def apply_patches() -> None:
    global _APPLIED
    if _APPLIED:
        return
    _APPLIED = True
    _patch_model_registry()
    _patch_quantization()
    _patch_deep_gemm_support()

    from vllm_mistral5 import patches_config, patches_moe, patches_vision

    patches_config.apply()
    patches_moe.apply()
    patches_vision.apply()
