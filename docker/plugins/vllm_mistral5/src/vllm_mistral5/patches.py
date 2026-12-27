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
    """Allow DeepGEMM on SM121 (GB10), matching upstream main.

    Mistral 5's DSA indexer pads its Q heads to 32 for DeepGEMM's MQA-logits
    kernels only when `is_deep_gemm_supported()` is true; 0.35 excluded SM121
    even though the stack supports it.
    """
    from vllm.platforms.cuda import CudaPlatform

    if getattr(CudaPlatform.support_deep_gemm, "_mistral5_unlocked", False):
        return

    def support_deep_gemm(cls) -> bool:
        """Currently, only Hopper and Blackwell GPUs are supported."""
        return (
            cls.is_device_capability(90)
            or cls.is_device_capability_family(100)
            or cls.is_device_capability_family(120)
        )

    support_deep_gemm._mistral5_unlocked = True
    CudaPlatform.support_deep_gemm = classmethod(support_deep_gemm)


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
