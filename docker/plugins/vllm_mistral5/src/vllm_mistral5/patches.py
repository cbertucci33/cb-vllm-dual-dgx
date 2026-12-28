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
    """Treat SM121 as DeepGEMM-capable inside the Mistral 5 indexer only."""
    from vllm.platforms import current_platform
    from vllm_mistral5.models.mistral5.nvidia import indexer as indexer_mod

    if getattr(indexer_mod, "_mistral5_deep_gemm_unlocked", False):
        return

    def support_deep_gemm() -> bool:
        return (
            current_platform.is_device_capability(90)
            or current_platform.is_device_capability_family(100)
            or current_platform.is_device_capability_family(120)
        )

    indexer_mod.is_deep_gemm_supported = support_deep_gemm
    indexer_mod._mistral5_deep_gemm_unlocked = True


def _patch_ll_bf16_splitk() -> None:
    """Install the fixed Cute-DSL split-K BF16 kernel (upstream sync fix)."""
    try:
        import vllm.model_executor.kernels.linear.cute_dsl._ll_bf16_splitk as core
    except ImportError:
        return
    if getattr(core, "_mistral5_fixed", False):
        return
    from vllm_mistral5.vendor import ll_bf16_splitk as fixed

    core.LLBf16SplitK = fixed.LLBf16SplitK
    core._mistral5_fixed = True


def apply_patches() -> None:
    global _APPLIED
    if _APPLIED:
        return
    _APPLIED = True
    _patch_model_registry()
    _patch_quantization()
    _patch_deep_gemm_support()
    _patch_ll_bf16_splitk()

    from vllm_mistral5 import patches_config, patches_moe, patches_vision

    patches_config.apply()
    patches_moe.apply()
    patches_vision.apply()
