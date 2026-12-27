# SPDX-License-Identifier: Apache-2.0
"""Runtime hooks that teach vLLM 0.35 about Mistral 5 without editing core.

Each hook wraps a core lookup so the Mistral 5 classes and quantization
methods resolve to this package.  Paths that are only type annotations or
docstrings upstream (QuantizationMethods literal, MTPModelTypes literal,
KernelConfig docstring) need no runtime patch.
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

    orig = q.get_quantization_config
    if getattr(orig, "_mistral5_wrapped", False):
        return

    def get_quantization_config(quantization: str):
        if quantization == "mistral5":
            from vllm_mistral5.models.mistral5.quant_config import Mistral5QuantConfig

            return Mistral5QuantConfig
        return orig(quantization)

    get_quantization_config._mistral5_wrapped = True  # type: ignore[attr-defined]
    q.get_quantization_config = get_quantization_config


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
    _patch_ll_bf16_splitk()

    from vllm_mistral5 import patches_config, patches_moe, patches_vision

    patches_config.apply()
    patches_moe.apply()
    patches_vision.apply()
