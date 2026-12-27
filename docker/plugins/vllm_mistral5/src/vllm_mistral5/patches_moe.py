# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Runtime hooks for Mistral 5 MoE activation and MXFP4 expert support.

Installs idempotent monkeypatches on this vLLM checkout's core MoE modules so
the Mistral 5 plugin can use:

* `MoEActivation.CLAMPED_RELU2_NO_MUL` and its tanh clamp limit;
* the FlashInfer CuTe-DSL MXFP4/MXFP8 expert backend, pointed at the plugin's
  vendored `FlashInferCuteDSLMxfp4Experts`;
* the corresponding oracle, quantization-config, FlashInfer and Humming
  activation mappings.

Everything else keeps the core behaviour unchanged.  Functions that core
modules may have imported by value before plugin registration are rebound in
already-loaded `vllm` modules.
"""

import contextvars
import dataclasses
import functools
import logging
import sys

logger = logging.getLogger("vllm_mistral5")

_UNSET = object()
_CLAMPED_LIMIT: contextvars.ContextVar[object] = contextvars.ContextVar(
    "vllm_mistral5_clamped_relu2_limit", default=_UNSET
)
_APPLIED = False

_CLAMPED_RELU2_IMPL = (
    "[](float a) {{ "
    "const float clamped = __bfloat162float("
    "__float2bfloat16_rn({limit} * tanhf(a / {limit}))); "
    "return fmaxf(clamped, 0.f) * fmaxf(clamped, 0.f); "
    "}}(a)"
)


def _add_enum_member(enum_cls, name: str, value: str):
    """Add a member to an existing Enum class without recreating the class."""
    existing = enum_cls.__members__.get(name)
    if existing is not None:
        if existing.value != value:
            raise RuntimeError(
                f"Enum {enum_cls.__name__}.{name} already has value "
                f"{existing.value!r}, expected {value!r}"
            )
        return existing

    if value in enum_cls._value2member_map_:
        raise RuntimeError(
            f"Enum {enum_cls.__name__} already has value {value!r}"
        )

    member = object.__new__(enum_cls)
    member._name_ = name
    member._value_ = value
    # Bypass EnumMeta.__setattr__'s member-reassignment guard.
    type.__setattr__(enum_cls, name, member)
    enum_cls._member_map_[name] = member
    enum_cls._value2member_map_[value] = member
    enum_cls._member_names_.append(name)
    return member


def _replace_refs(old, new) -> None:
    """Rebind by-value imports of `old` in loaded vLLM modules to `new`."""
    for module_name, module in list(sys.modules.items()):
        if module is None:
            continue
        if module_name != "vllm" and not module_name.startswith("vllm."):
            continue
        namespace = getattr(module, "__dict__", None)
        if not namespace:
            continue
        for attr, value in list(namespace.items()):
            if value is old:
                try:
                    setattr(module, attr, new)
                except Exception:  # pragma: no cover - defensive
                    logger.debug(
                        "Could not rebind %s.%s", module_name, attr
                    )


def _install(module, attr: str, old, new) -> None:
    """Publish a patched callable and update already-bound imports."""
    setattr(module, attr, new)
    _replace_refs(old, new)


def _patch_activation() -> None:
    """Add CLAMPED_RELU2_NO_MUL and its activation config field."""
    from vllm.model_executor.layers.fused_moe import activation as act

    member = _add_enum_member(
        act.MoEActivation, "CLAMPED_RELU2_NO_MUL", "clamped_relu2_no_mul"
    )

    if member not in act._APPLY_MOE_ACTIVATIONS:
        act._APPLY_MOE_ACTIVATIONS = frozenset(
            set(act._APPLY_MOE_ACTIVATIONS) | {member}
        )

    old_cfg = act.ApplyMoEActivationConfig
    if not getattr(old_cfg, "_mistral5_extended", False):

        @dataclasses.dataclass(frozen=True, slots=True)
        class ApplyMoEActivationConfig(old_cfg):
            """ApplyMoEActivationConfig with the clamped-ReLU2 limit."""

            activation_clamped_relu2_limit: float | None = None

            @classmethod
            def from_configs(cls, moe_config, quant_config):
                clamp_limit = quant_config.gemm1_clamp_limit
                if clamp_limit is None:
                    clamp_limit = moe_config.swiglu_limit
                alpha = quant_config.gemm1_alpha
                if alpha is None:
                    alpha = moe_config.swiglu_alpha
                beta = quant_config.gemm1_beta
                if beta is None:
                    beta = moe_config.swiglu_beta
                return cls(
                    clamp_limit=clamp_limit,
                    alpha=1.0 if alpha is None else alpha,
                    beta=0.0 if beta is None else beta,
                    activation_situ_beta=moe_config.activation_situ_beta,
                    activation_situ_linear_beta=(
                        moe_config.activation_situ_linear_beta
                    ),
                    activation_clamped_relu2_limit=getattr(
                        moe_config, "activation_clamped_relu2_limit", None
                    ),
                )

        ApplyMoEActivationConfig._mistral5_extended = True

        def _old_from_configs(cls, moe_config, quant_config):
            return ApplyMoEActivationConfig.from_configs(
                moe_config, quant_config
            )

        old_cfg.from_configs = classmethod(_old_from_configs)
        act._DEFAULT_APPLY_MOE_ACTIVATION_CONFIG = ApplyMoEActivationConfig()
        _install(
            act,
            "ApplyMoEActivationConfig",
            old_cfg,
            ApplyMoEActivationConfig,
        )

    orig_apply = act.apply_moe_activation
    if not getattr(orig_apply, "_mistral5_wrapped", False):

        @functools.wraps(orig_apply)
        def apply_moe_activation(
            activation,
            output,
            input,
            *,
            activation_config=None,
            topk_ids=None,
            expert_map=None,
            valid_token_counts=None,
        ):
            if activation == member and valid_token_counts is None:
                config = (
                    act._DEFAULT_APPLY_MOE_ACTIVATION_CONFIG
                    if activation_config is None
                    else activation_config
                )
                act._validate_moe_activation_shapes(
                    activation, output, input, expected_dim=2
                )
                limit = getattr(
                    config, "activation_clamped_relu2_limit", None
                )
                assert limit is not None, (
                    "CLAMPED_RELU2_NO_MUL requires "
                    "activation_clamped_relu2_limit from FusedMoEConfig"
                )
                import torch
                import torch.nn.functional as F

                clamped = (
                    limit * torch.tanh(input.float() / limit)
                ).to(input.dtype)
                output.copy_(F.relu(clamped).square())
                return output
            return orig_apply(
                activation,
                output,
                input,
                activation_config=activation_config,
                topk_ids=topk_ids,
                expert_map=expert_map,
                valid_token_counts=valid_token_counts,
            )

        apply_moe_activation._mistral5_wrapped = True
        _install(act, "apply_moe_activation", orig_apply, apply_moe_activation)


def _patch_fused_moe_config() -> None:
    """Add activation_clamped_relu2_limit to FusedMoEConfig."""
    import vllm.model_executor.layers.fused_moe.config as cfg

    cls = cfg.FusedMoEConfig
    if getattr(cls, "_mistral5_clamped_limit_patched", False):
        return

    cls.activation_clamped_relu2_limit = None
    orig_init = cls.__init__

    @functools.wraps(orig_init)
    def __init__(self, *args, **kwargs):
        limit = kwargs.pop("activation_clamped_relu2_limit", _UNSET)
        orig_init(self, *args, **kwargs)
        if limit is _UNSET:
            limit = _CLAMPED_LIMIT.get()
        if limit is not _UNSET:
            object.__setattr__(
                self, "activation_clamped_relu2_limit", limit
            )

    cls.__init__ = __init__
    cls._mistral5_clamped_limit_patched = True


def _patch_fused_moe_factory() -> None:
    """Accept activation_clamped_relu2_limit in FusedMoEFactory."""
    import vllm.model_executor.layers.fused_moe.layer as layer_mod

    orig_factory = layer_mod.FusedMoEFactory
    if getattr(orig_factory, "_mistral5_clamped_limit_wrapped", False):
        return

    @functools.wraps(orig_factory)
    def FusedMoEFactory(*args, **kwargs):
        limit = kwargs.pop("activation_clamped_relu2_limit", _UNSET)
        token = _CLAMPED_LIMIT.set(limit)
        try:
            runner = orig_factory(*args, **kwargs)
        finally:
            _CLAMPED_LIMIT.reset(token)
        if limit is not _UNSET:
            moe_config = getattr(runner, "moe_config", None)
            if moe_config is not None:
                try:
                    object.__setattr__(
                        moe_config,
                        "activation_clamped_relu2_limit",
                        limit,
                    )
                except Exception:  # pragma: no cover - defensive
                    logger.debug(
                        "Could not set activation_clamped_relu2_limit on %s",
                        type(moe_config).__name__,
                    )
        return runner

    FusedMoEFactory._mistral5_clamped_limit_wrapped = True
    _install(layer_mod, "FusedMoEFactory", orig_factory, FusedMoEFactory)


def _patch_flashinfer_utils() -> None:
    """Map CLAMPED_RELU2_NO_MUL to FlashInfer's ClampedRelu2."""
    import vllm.model_executor.layers.quantization.utils.flashinfer_utils as fu
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation

    member = MoEActivation.CLAMPED_RELU2_NO_MUL
    orig = fu.activation_to_flashinfer_type
    if getattr(orig, "_mistral5_wrapped", False):
        return

    @functools.wraps(orig)
    def activation_to_flashinfer_type(activation):
        if activation == member:
            from flashinfer.fused_moe.core import ActivationType

            clamped_relu2 = getattr(ActivationType, "ClampedRelu2", None)
            if clamped_relu2 is None:
                raise ValueError(
                    "The installed FlashInfer does not support ClampedRelu2"
                )
            return clamped_relu2
        return orig(activation)

    activation_to_flashinfer_type._mistral5_wrapped = True
    _install(
        fu,
        "activation_to_flashinfer_type",
        orig,
        activation_to_flashinfer_type,
    )


def _patch_humming_activation() -> None:
    """Teach Humming's activation table about CLAMPED_RELU2_NO_MUL."""
    import vllm.model_executor.layers.quantization.utils.humming.activation as ha
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation

    member = MoEActivation.CLAMPED_RELU2_NO_MUL
    if member not in ha._HUMMING_ACTIVATIONS:
        ha._HUMMING_ACTIVATIONS[member] = {
            "activation_type": "unary",
            "activation_impl": _CLAMPED_RELU2_IMPL,
        }

    orig = ha.get_humming_activation
    if getattr(orig, "_mistral5_wrapped", False):
        return

    @functools.wraps(orig)
    def get_humming_activation(activation, config=None):
        if activation == member:
            if config is None:
                config = ha.ApplyMoEActivationConfig()
            limit_value = getattr(
                config, "activation_clamped_relu2_limit", None
            )
            if limit_value is None:
                raise ValueError(
                    "CLAMPED_RELU2_NO_MUL requires "
                    "activation_clamped_relu2_limit"
                )
            limit = f"({float(limit_value)}f)"
            definition = ha._HUMMING_ACTIVATIONS[activation].copy()
            definition["activation_impl"] = definition[
                "activation_impl"
            ].format(limit=limit)
            return definition
        return orig(activation, config)

    get_humming_activation._mistral5_wrapped = True
    _install(
        ha, "get_humming_activation", orig, get_humming_activation
    )


def _patch_mxfp4_oracle() -> None:
    """Add the FlashInfer CuTe-DSL MXFP4 backend to the oracle."""
    import vllm.model_executor.layers.fused_moe.oracle.mxfp4 as mx

    if getattr(mx, "_mistral5_patched", False):
        return

    backend_enum = mx.Mxfp4MoeBackend
    new_backend = _add_enum_member(
        backend_enum,
        "FLASHINFER_CUTEDSL_MXFP4_MXFP8",
        "FLASHINFER_CUTEDSL_MXFP4_MXFP8",
    )

    orig_backend_to_kernel_cls = mx.backend_to_kernel_cls

    def backend_to_kernel_cls(backend):
        if backend == new_backend:
            from vllm_mistral5.experts.flashinfer_cutedsl_mxfp4_moe import (
                FlashInferCuteDSLMxfp4Experts,
            )

            return [FlashInferCuteDSLMxfp4Experts]
        return orig_backend_to_kernel_cls(backend)

    backend_to_kernel_cls._mistral5_wrapped = True
    _install(
        mx,
        "backend_to_kernel_cls",
        orig_backend_to_kernel_cls,
        backend_to_kernel_cls,
    )

    orig_map = mx.map_mxfp4_backend

    def map_mxfp4_backend(runner_backend):
        if runner_backend == "flashinfer_cutedsl":
            return [new_backend]
        return orig_map(runner_backend)

    map_mxfp4_backend._mistral5_wrapped = True
    _install(mx, "map_mxfp4_backend", orig_map, map_mxfp4_backend)

    orig_priority = mx._get_priority_backends

    def _get_priority_backends():
        backends = list(orig_priority())
        anchor = backend_enum.FLASHINFER_TRTLLM_MXFP4_MXFP8
        if (
            new_backend not in backends
            and anchor in backends
        ):
            backends.insert(backends.index(anchor) + 1, new_backend)
        return backends

    _get_priority_backends._mistral5_wrapped = True
    _install(
        mx, "_get_priority_backends", orig_priority, _get_priority_backends
    )

    orig_activation_key = mx._backend_activation_key

    def _backend_activation_key(backend):
        if backend == new_backend:
            return mx.kMxfp8Dynamic
        return orig_activation_key(backend)

    _backend_activation_key._mistral5_wrapped = True
    _install(
        mx,
        "_backend_activation_key",
        orig_activation_key,
        _backend_activation_key,
    )

    orig_round_up = mx.mxfp4_round_up_hidden_size_and_intermediate_size

    def mxfp4_round_up_hidden_size_and_intermediate_size(
        backend, hidden_size, intermediate_size, activation=None
    ):
        if backend == new_backend:
            return (
                mx.round_up(hidden_size, 128),
                mx.round_up(intermediate_size, 128),
            )
        return orig_round_up(
            backend, hidden_size, intermediate_size, activation
        )

    mxfp4_round_up_hidden_size_and_intermediate_size._mistral5_wrapped = True
    _install(
        mx,
        "mxfp4_round_up_hidden_size_and_intermediate_size",
        orig_round_up,
        mxfp4_round_up_hidden_size_and_intermediate_size,
    )

    orig_quant_config = mx.make_mxfp4_moe_quant_config

    def make_mxfp4_moe_quant_config(
        mxfp4_backend,
        w1_scale,
        w2_scale,
        gemm1_alpha=None,
        gemm1_beta=None,
        swiglu_limit=None,
        w1_bias=None,
        w2_bias=None,
        a1_scale=None,
        a2_scale=None,
        layer=None,
    ):
        if mxfp4_backend == new_backend:
            return mx.mxfp4_mxfp8_moe_quant_config(
                w1_bias=w1_bias,
                w2_bias=w2_bias,
                w1_scale=w1_scale,
                w2_scale=w2_scale,
                gemm1_alpha=gemm1_alpha,
                gemm1_beta=gemm1_beta,
                gemm1_clamp_limit=swiglu_limit,
                mx_alignment=128,
                is_scale_swizzled=False,
            )
        return orig_quant_config(
            mxfp4_backend,
            w1_scale,
            w2_scale,
            gemm1_alpha,
            gemm1_beta,
            swiglu_limit,
            w1_bias,
            w2_bias,
            a1_scale,
            a2_scale,
            layer,
        )

    make_mxfp4_moe_quant_config._mistral5_wrapped = True
    _install(
        mx,
        "make_mxfp4_moe_quant_config",
        orig_quant_config,
        make_mxfp4_moe_quant_config,
    )

    orig_convert = mx.convert_weight_to_mxfp4_moe_kernel_format

    def convert_weight_to_mxfp4_moe_kernel_format(
        mxfp4_backend,
        layer,
        w13_weight,
        w2_weight,
        w13_weight_scale,
        w2_weight_scale,
        w13_bias=None,
        w2_bias=None,
        _cache_permute_indices=None,
        activation=None,
        use_separated_a4w4=False,
        activation_key=None,
    ):
        if mxfp4_backend == new_backend:
            from vllm_mistral5.experts.flashinfer_cutedsl_mxfp4_moe import (
                FlashInferCuteDSLMxfp4Experts,
            )

            return FlashInferCuteDSLMxfp4Experts.prepare_mxfp4_weights(
                layer,
                w13_weight,
                w2_weight,
                w13_weight_scale,
                w2_weight_scale,
                w13_bias,
                w2_bias,
                activation_key,
            )
        return orig_convert(
            mxfp4_backend,
            layer,
            w13_weight,
            w2_weight,
            w13_weight_scale,
            w2_weight_scale,
            w13_bias,
            w2_bias,
            _cache_permute_indices,
            activation,
            use_separated_a4w4,
            activation_key,
        )

    convert_weight_to_mxfp4_moe_kernel_format._mistral5_wrapped = True
    _install(
        mx,
        "convert_weight_to_mxfp4_moe_kernel_format",
        orig_convert,
        convert_weight_to_mxfp4_moe_kernel_format,
    )

    mx._mistral5_patched = True


def _patch_modular_kernel_aliases() -> None:
    """Provide newer modular_kernel type aliases the vendored experts import."""
    from typing import Any

    import torch

    import vllm.model_executor.layers.fused_moe.modular_kernel as mk

    if not hasattr(mk, "Mxfp4MoEWeights"):
        mk.Mxfp4MoEWeights = tuple[
            torch.Tensor,
            torch.Tensor,
            Any,
            Any,
            torch.Tensor | None,
            torch.Tensor | None,
        ]


def _patch_marlin_mxfp4_prep() -> None:
    """Repack non-gated MXFP4 experts by their actual weight shapes.

    Mistral 5 routed experts are non-gated: w13 is (E, N, K//2), not
    (E, 2N, K//2). The 0.35 helper assumes the gated layout, so install the
    upstream shape-deriving version.
    """
    import torch

    import vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 as mf

    if getattr(mf.prepare_moe_mxfp4_layer_for_marlin, "_mistral5_fixed", False):
        return

    def prepare_moe_mxfp4_layer_for_marlin(
        layer, w13, w2, w13_scale, w2_scale, w13_bias, w2_bias
    ):
        """Repack MXFP4 MoE weights and scales for Marlin (gated or not)."""
        group_size = 32
        e = w13.shape[0]
        w13_n, w13_k = w13.shape[1], w13.shape[2] * 2
        w2_n, w2_k = w2.shape[1], w2.shape[2] * 2
        param_dtype = layer.params_dtype

        assert w13.shape == (e, w13_n, w13_k // 2)
        assert w2.shape == (e, w2_n, w2_k // 2)
        w13 = mf._repack_marlin_experts(w13, w13_n, w13_k)
        w2 = mf._repack_marlin_experts(w2, w2_n, w2_k)

        def permute_scales(scales, size_n, size_k):
            scales = scales.view(torch.float8_e8m0fnu).to(param_dtype)
            outs = []
            for i in range(e):
                ms = mf.marlin_permute_scales(
                    s=scales[i].T, size_k=size_k, size_n=size_n, group_size=group_size
                )
                outs.append(mf.mxfp4_marlin_process_scales(ms))
            return torch.cat([x.unsqueeze(0) for x in outs], 0)

        w13_scale = permute_scales(w13_scale, w13_n, w13_k)
        w2_scale = permute_scales(w2_scale, w2_n, w2_k)

        def permute_bias(bias):
            if bias is None:
                return None
            bias = bias.to(param_dtype)
            outs = [
                mf.marlin_permute_bias(bias[i]).unsqueeze(0) for i in range(e)
            ]
            return torch.cat(outs, 0)

        return (
            w13,
            w2,
            w13_scale,
            w2_scale,
            permute_bias(w13_bias),
            permute_bias(w2_bias),
        )

    prepare_moe_mxfp4_layer_for_marlin._mistral5_fixed = True
    mf.prepare_moe_mxfp4_layer_for_marlin = prepare_moe_mxfp4_layer_for_marlin


def apply() -> None:
    """Install all Mistral 5 MoE runtime hooks (idempotent)."""
    global _APPLIED
    if _APPLIED:
        return
    _patch_modular_kernel_aliases()
    _patch_activation()
    _patch_fused_moe_config()
    _patch_fused_moe_factory()
    _patch_flashinfer_utils()
    _patch_humming_activation()
    _patch_mxfp4_oracle()
    _patch_marlin_mxfp4_prep()
    _APPLIED = True
