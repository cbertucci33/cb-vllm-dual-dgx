# SPDX-License-Identifier: Apache-2.0
"""Runtime hooks for the Mistral 5 config layer.

Installs, for vLLM 0.35 without editing core:

- ``Mistral5Config`` and the ``is_mistral5`` path of
  ``vllm.transformers_utils.configs.mistral.adapt_config_dict``, including the
  vision argument remap and ``get_mistral5_mtp_config``.
- The ``Mistral5ForCausalLMConfig`` model-config hook for
  ``Mistral5ForCausalLM`` and ``Mistral5ForConditionalGeneration``.
- The Mistral 5 MTP draft-config dispatch in ``SpeculativeConfig``.
- The Mistral 5 architectures in the breakable-CUDA-graph default set.
- ``vllm::mistral5_gdp_attention`` in ``CompilationConfig._attention_ops``.
- The ``DraftModelSpeculatorConfig`` draft ``max_model_len`` sizing.
"""

from __future__ import annotations

import copy
import logging
import sys
from typing import Any, Literal, get_args

logger = logging.getLogger("vllm_mistral5")

_APPLIED = False


def _expand_mistral5_layer_pattern(values: list[str], target_len: int) -> list[str]:
    """Expand a Mistral 5 per-sublayer pattern to ``target_len`` entries."""
    if len(values) == target_len:
        return list(values)
    if len(values) == 1:
        return values * target_len
    if target_len % len(values) == 0:
        return values * (target_len // len(values))
    raise ValueError(f"Cannot expand pattern of length {len(values)} to {target_len}")


def _remap_mistral5_args(config: dict[str, Any]) -> dict[str, Any]:
    """Map Mistral 5 params.json fields into vLLM-native config fields."""
    from vllm_mistral5.models.layer_pattern import parse_hybrid_layer_pattern

    # Consolidated Mistral 5 checkpoints store BF16 weights alongside FP32
    # scales and router biases, causing generic safetensors dtype inference
    # to pick FP32.
    dtype = config.get("dtype")
    if dtype == "float32" or str(dtype) == "torch.float32":
        config["dtype"] = "bfloat16"

    # Checkpoints quantize the routed experts, and optionally the other linears.
    quantization = config.pop("quantization", None)
    if (config.get("converted") or {}).get("PackMxfp4RoutedExperts"):
        config["quantization_config"] = {
            "quant_method": "mistral5",
            "mxfp8_linears": bool(quantization),
        }
    elif quantization:
        raise ValueError(
            "Quantized Mistral5 checkpoints need packed MXFP4 routed experts."
        )

    # Mistral 5 params.json states its context as ``max_seq_len`` and has no
    # ``max_position_embeddings``, which the generic remap defaults to 128000:
    # serving the checkpoint's length then needs VLLM_ALLOW_LONG_MAX_MODEL_LEN.
    config["max_position_embeddings"] = max(
        config.get("max_position_embeddings") or 0,
        config.get("max_seq_len") or 128_000,
    )

    gdp = config.pop("gdp")
    wide_residual = config.pop("residual")["wide_residual"]
    moe = config.pop("moe")

    for name, value, required in (
        ("layer_naming_convention", config.pop("layer_naming_convention"), "megatron"),
        ("ffn_type", config.pop("ffn_type"), "squared_relu"),
        ("nope", config.get("nope"), "nope"),
        ("moe.shortcut_moe_pos1", moe.pop("shortcut_moe_pos1"), True),
        ("moe.expert_latent_rms_norm", moe.pop("expert_latent_rms_norm"), True),
    ):
        if value != required:
            raise ValueError(f"Mistral5 expects {name}={required!r}, got {value!r}.")

    config["hidden_act"] = "clamped_relu2"
    config["activation_tanh_clamp_scale"] = float(
        config.pop("squared_relu_tanh_clamp_scale")
    )

    pattern = config["hybrid_layer_pattern"]
    layer_types, ffn_layer_types = parse_hybrid_layer_pattern(pattern)
    if len(pattern) != config["num_hidden_layers"]:
        raise ValueError(
            f"hybrid_layer_pattern={pattern!r} has {len(pattern)} sublayers, "
            f"but n_layers={config['num_hidden_layers']}."
        )
    config["num_hidden_layers"] = len(layer_types)
    config["layer_types"] = layer_types
    config["ffn_layer_types"] = ffn_layer_types
    config["first_k_dense_replace"] = next(
        (idx for idx, ffn in enumerate(ffn_layer_types) if ffn == "moe"),
        len(ffn_layer_types),
    )

    # GDP linear attention
    decay = gdp.get("decay") or {
        "activation": "softplus",
        "lower_bound": gdp.get("decay_lower_bound"),
    }
    if (
        gdp["n_v_heads"] != gdp["n_qk_heads"]
        or gdp["output_gate"] != "mamba2"
        or decay["activation"] != "softplus"
    ):
        raise ValueError(
            "Mistral5 GDP requires n_qk_heads == n_v_heads, "
            f"output_gate='mamba2', and softplus decay, got {gdp}."
        )
    config["linear_attention_type"] = "gdp"
    config["linear_num_key_heads"] = gdp["n_qk_heads"]
    config["linear_num_value_heads"] = gdp["n_v_heads"]
    config["linear_key_head_dim"] = gdp["qk_head_dim"]
    config["linear_value_head_dim"] = gdp["v_head_dim"]
    config["linear_conv_kernel_dim"] = gdp["conv_kernel_size"]
    config["linear_num_householder"] = gdp["num_householder"]
    config["linear_decay_lower_bound"] = decay["lower_bound"]

    # Wide residual
    config["num_residual_streams"] = wide_residual["num_residuals"]
    config["wide_residual_max_forget"] = float(wide_residual["retention"]["max_forget"])

    # Latent shortcut MoE
    config["n_routed_experts"] = moe["num_experts"]
    config["num_experts_per_tok"] = moe["num_experts_per_tok"]
    config["moe_intermediate_size"] = moe["expert_hidden_dim"]
    config["moe_latent_size"] = moe["expert_latent_dim"]
    config["n_shared_experts"] = moe.get("num_shared_experts", 1)
    config["routed_scaling_factor"] = float(moe.get("routed_scale", 1.0))
    config["n_group"] = moe.get("num_expert_groups", 1)
    config["topk_group"] = moe.get("num_expert_groups_per_tok", 1)
    config["use_load_balancing_bias"] = bool(moe.get("use_load_balancing_bias", True))
    config["router_bias_space"] = moe.get("router_bias_space", "score")
    renorm_strategy = moe.get("renorm_strategy", "NORMALIZED_SIGMOID")
    config["scoring_func"] = (
        "sigmoid" if renorm_strategy == "NORMALIZED_SIGMOID" else "softmax"
    )
    config["norm_topk_prob"] = renorm_strategy in (
        "NORMALIZED_SIGMOID",
        "WEIGHTS",
    )

    # DSA sparse MQA & indexer
    dsa = config.pop("dsa", None)
    if dsa and dsa.get("topk"):
        config["index_topk"] = int(dsa["topk"])
        config["index_n_heads"] = int(dsa["n_heads"])
        config["index_head_dim"] = int(dsa["head_dim"])
        config["indexer_norm_eps"] = float(dsa.get("norm_eps", 1e-6))
        config["dsa_fp8_indexer"] = bool(dsa.get("fp8_indexer", True))
        config["dsa_fp8_kv_cache"] = bool(dsa.get("fp8_kv_cache", False))
        config["dsa_fp8_kv_cache_scale_floor"] = float(
            dsa.get("fp8_kv_cache_scale_floor") or 0.0
        )
        config["dsa_fp8_indexer_k_amax_floor"] = float(
            dsa.get("fp8_indexer_k_amax_floor") or 0.0
        )
        config["dsa_fp8_indexer_q_amax_floor"] = float(
            dsa.get("fp8_indexer_q_amax_floor") or 0.0
        )
        config["indexer_ssmax_scaling"] = bool(dsa.get("ssmax_scaling", False))
        config["index_kv_dtype"] = "fp8" if config["dsa_fp8_indexer"] else "bf16"
        sharing_str = dsa.get("sharing")
        if sharing_str is not None:
            sublayer_sharing = _expand_mistral5_layer_pattern(
                sharing_str.split(","), len(pattern)
            )
            block_sharing = [
                mode
                for mode, ch in zip(sublayer_sharing, pattern, strict=True)
                if ch in "M*"
            ]
            config["index_topk_pattern"] = [
                {"full": "F", "shared": "S", "off": "D"}[mode] for mode in block_sharing
            ]
        else:
            config["index_topk_pattern"] = [
                "F" if lt == "full_attention" else "D" for lt in layer_types
            ]

    if config.pop("unemb_logits_in_fp32", False):
        config["head_dtype"] = "float32"

    mtp = config.pop("mtp", None)
    if isinstance(mtp, dict) and mtp:
        if mtp.get("index_share_for_mtp_iteration", False):
            raise NotImplementedError(
                "Mistral 5 MTP does not support index_share_for_mtp_iteration"
            )
        config["mtp_config"] = mtp
    config["model_type"] = "mistral5"
    return config


def get_mistral5_mtp_config(text_config: Any) -> Any:
    """Build the draft HF config for a Mistral 5 sequential MTP head."""
    mtp = getattr(text_config, "mtp_config", None) or {}
    if not mtp or mtp.get("dspark") is not None:
        raise ValueError(
            "Mistral 5 MTP requires a sequential `mtp` block in params.json"
        )
    norm_strategy = str(mtp.get("norm_strategy", "eagle"))
    if norm_strategy not in ("eagle", "megatron"):
        raise NotImplementedError(
            f"Mistral 5 MTP does not support norm_strategy={norm_strategy!r}"
        )
    n_layers = int(mtp["n_layers"])
    depth = int(mtp["depth"])
    is_moe = bool(mtp.get("is_moe", False))

    config = copy.deepcopy(text_config)
    del config.mtp_config

    for inherited_field in (
        "hybrid_layer_pattern",
        "residual_max_forget",
        "index_topk",
        "index_n_heads",
        "index_head_dim",
        "index_kv_dtype",
        "index_topk_pattern",
        "indexer_norm_eps",
        "dsa_fp8_indexer",
        "dsa_fp8_indexer_k_amax_floor",
        "dsa_fp8_indexer_q_amax_floor",
        "indexer_ssmax_scaling",
    ):
        if hasattr(config, inherited_field):
            delattr(config, inherited_field)

    updates: dict[str, Any] = {
        "model_type": "mistral5_mtp",
        "architectures": ["Mistral5MTP"],
        "num_hidden_layers": n_layers,
        # Mistral5MTP is a single shared sequential MTP module repeated
        # num_speculative_tokens times; n_predict=1 keeps vLLM on the single-
        # module sequential MTP path instead of MultiModuleMTPSpeculator.
        "n_predict": 1,
        "mtp_depth": depth,
        "layer_types": ["full_attention"] * n_layers,
        "ffn_layer_types": ["moe" if is_moe else "dense"] * n_layers,
        "num_residual_streams": 1,
        "latent_moe_shortcut": bool(mtp.get("shortcut_moe", False)),
        "mtp_norm_strategy": norm_strategy,
    }

    dsa = mtp.get("dsa")
    if isinstance(dsa, dict) and dsa.get("topk"):
        if dsa.get("sharing") is not None:
            raise ValueError(
                "Invalid mtp.dsa draft config: mtp.dsa.sharing is not supported"
            )
        fp8_indexer = bool(dsa.get("fp8_indexer", True))
        updates.update(
            {
                "index_topk": int(dsa["topk"]),
                "index_n_heads": int(dsa["n_heads"]),
                "index_head_dim": int(dsa["head_dim"]),
                "indexer_norm_eps": float(dsa.get("norm_eps", 1e-6)),
                "dsa_fp8_indexer": fp8_indexer,
                "dsa_fp8_indexer_k_amax_floor": float(
                    dsa.get("fp8_indexer_k_amax_floor") or 0.0
                ),
                "dsa_fp8_indexer_q_amax_floor": float(
                    dsa.get("fp8_indexer_q_amax_floor") or 0.0
                ),
                "indexer_ssmax_scaling": bool(dsa.get("ssmax_scaling", False)),
                "index_kv_dtype": "fp8" if fp8_indexer else "bf16",
                "index_topk_pattern": ["F"] * n_layers,
            }
        )
        if "fp8_kv_cache" in dsa:
            updates["dsa_fp8_kv_cache"] = bool(dsa["fp8_kv_cache"])
        if "fp8_kv_cache_scale_floor" in dsa:
            updates["dsa_fp8_kv_cache_scale_floor"] = float(
                dsa["fp8_kv_cache_scale_floor"] or 0.0
            )
    else:
        for dsa_kv_field in ("dsa_fp8_kv_cache", "dsa_fp8_kv_cache_scale_floor"):
            if hasattr(config, dsa_kv_field):
                delattr(config, dsa_kv_field)

    config.update(updates)
    return config


def _is_mistral5_params(config_dict: dict[str, Any]) -> bool:
    """Whether a Mistral-format params dict is a Mistral 5 checkpoint."""
    return bool(config_dict.get("hybrid_layer_pattern")) and bool(
        config_dict.get("gdp")
    )


def _ensure_mistral5_config_class(mistral_mod: Any) -> type:
    """Return Mistral5Config and publish it on the core configs module."""
    existing = getattr(mistral_mod, "Mistral5Config", None)
    if existing is not None:
        return existing

    # The class lives in the plugin package (vllm_mistral5.config) so spawned
    # workers can unpickle configs before general plugins are registered.
    from vllm_mistral5.config import Mistral5Config

    mistral_mod.Mistral5Config = Mistral5Config
    return Mistral5Config


def _adapt_mistral5_config_dict(
    config_dict: dict[str, Any], defaults: dict[str, Any]
) -> Any:
    """The Mistral 5 branch of `adapt_config_dict`, using our core remaps."""
    from transformers import PreTrainedConfig

    import vllm.transformers_utils.configs.mistral as m

    config_dict = m._remap_general_mistral_args(config_dict)
    config_dict = m._remap_mistral_sliding_window(config_dict)

    # Upstream skips the generic quantization remap for Mistral 5; the
    # checkpoint's quantization block is consumed by `_remap_mistral5_args`.
    if bool(config_dict.get("qk_nope_head_dim")):
        config_dict = m._remap_mistral_mla_args(config_dict)

    if config_dict.get("model_type") == "mamba":
        config_dict["architectures"] = ["Mamba2ForCausalLM"]
    else:
        config_dict = _remap_mistral5_args(config_dict)
        config_dict["architectures"] = ["Mistral5ForCausalLM"]

    if bool(config_dict.get("yarn")):
        config_dict = m._remap_mistral_yarn_args(config_dict)

    if bool(config_dict.get("llama_4_scaling")):
        llama_4_scaling_config_keys = [
            "original_max_position_embeddings",
            "beta",
        ]
        assert all(
            key in config_dict["llama_4_scaling"]
            for key in llama_4_scaling_config_keys
        ), (
            "llama_4_scaling config should define the keys: "
            f"{','.join(llama_4_scaling_config_keys)}"
        )

    is_vision = (config_dict.get("multimodal") or {}).get(
        "vision_encoder_args"
    ) or config_dict.get("vision_encoder")
    is_audio = bool(
        ((config_dict.get("multimodal") or {}).get("whisper_model_args") or {}).get(
            "encoder_args"
        )
    )
    assert not (is_vision and is_audio), "Vision and audio are mutually exclusive"

    if is_vision:
        config_dict = m._remap_mistral_vision_args(config_dict)
    if is_audio:
        config_dict = m._remap_mistral_audio_args(config_dict)

    for k, v in defaults.items():
        config_dict.setdefault(k, v)

    config_cls = (
        m.Mistral5Config
        if not is_vision and not is_audio
        else PreTrainedConfig
    )
    config = config_cls.from_dict(config_dict)
    m.logger.debug("Initialized config %s", config)
    return config


def _install_mistral_config_handlers() -> None:
    """Patch the mistral config-format handler and its vision remap."""
    import vllm.transformers_utils.configs.mistral as mistral_mod

    original = mistral_mod.adapt_config_dict
    if getattr(original, "_mistral5_wrapped", False):
        return

    _ensure_mistral5_config_class(mistral_mod)
    mistral_mod.get_mistral5_mtp_config = get_mistral5_mtp_config

    original_vision = mistral_mod._remap_mistral_vision_args

    def vision_args(config: dict) -> dict:
        if config.get("architectures") != ["Mistral5ForCausalLM"]:
            return original_vision(config)
        from transformers import PreTrainedConfig

        if config.get("multimodal"):
            multimodal = config.pop("multimodal")
            if "vision_encoder_args" in multimodal:
                vision_config = dict(multimodal["vision_encoder_args"])
                for old_name, new_name in (
                    ("use_mlp_bias", "adapter_bias"),
                    ("mm_projector_id", "mm_projector_id"),
                    (
                        "projector_gelu_tanh_approximate",
                        "projector_gelu_tanh_approximate",
                    ),
                    ("spatial_merge_size", "spatial_merge_size"),
                    (
                        "add_pre_mm_projector_layer_norm",
                        "add_pre_mm_projector_layer_norm",
                    ),
                ):
                    if old_name in multimodal:
                        vision_config[new_name] = multimodal[old_name]
                    elif old_name in vision_config:
                        vision_config[new_name] = vision_config.pop(old_name)
                # Pixtral's VisionEncoderArgs requires these; Mistral 5 stores
                # the image size cap as `max_image_size` and the token id next
                # to the encoder.
                vision_config.setdefault(
                    "image_size", vision_config["max_image_size"]
                )
                vision_config.setdefault(
                    "image_token_id", multimodal["image_token_id"]
                )
            else:
                vision_config = multimodal
        else:
            vision_config = config.pop("vision_encoder")

        quant_config = config.get("quantization_config")
        head_dtype = config.get("head_dtype")
        config = {
            "model_type": "pixtral",
            "architectures": ["Mistral5ForConditionalGeneration"],
            "text_config": mistral_mod.Mistral5Config.from_dict(config),
            "vision_config": PreTrainedConfig.from_dict(vision_config),
        }
        if quant_config:
            config["quantization_config"] = quant_config
        if head_dtype is not None:
            config["head_dtype"] = head_dtype
        return config

    vision_args._mistral5_wrapped = True
    mistral_mod._remap_mistral_vision_args = vision_args

    def adapt_config_dict(config_dict: dict[str, Any], defaults: dict[str, Any]):
        if _is_mistral5_params(config_dict):
            return _adapt_mistral5_config_dict(config_dict, defaults)
        return original(config_dict, defaults)

    adapt_config_dict._mistral5_wrapped = True
    mistral_mod.adapt_config_dict = adapt_config_dict

    # `vllm.transformers_utils.config` imports adapt_config_dict by name at
    # module import; rebind that reference if the module is already loaded.
    config_mod = sys.modules.get("vllm.transformers_utils.config")
    if config_mod is not None:
        _rebind_references(config_mod, original, adapt_config_dict)


def _rebind_references(module: Any, original: Any, wrapper: Any) -> None:
    """Replace direct references to `original` in a module's globals."""
    for name, value in list(vars(module).items()):
        if value is original:
            setattr(module, name, wrapper)
        elif isinstance(value, dict):
            for key, item in list(value.items()):
                if item is original:
                    value[key] = wrapper
        elif isinstance(value, list):
            for idx, item in enumerate(value):
                if item is original:
                    value[idx] = wrapper


def _install_model_config_hook() -> None:
    """Register the Mistral 5 VerifyAndUpdateConfig hook."""
    import vllm.model_executor.models.config as mc

    class Mistral5ForCausalLMConfig(mc.VerifyAndUpdateConfig):
        """Model config verification for vLLM-native Mistral 5."""

        _mistral5_model_config_hook = True

        @staticmethod
        def verify_and_update_config(vllm_config: Any) -> None:
            mc.HybridAttentionMambaModelConfig.verify_and_update_config(
                vllm_config
            )

            # Use the checked-in MoE tactic tables unless the user asked for
            # autotuning. 0.35 keeps None as the "not set by the user"
            # sentinel until optimization-level defaults are applied, which
            # stands in for upstream's `config_utils.is_runtime_default`.
            kernel_config = vllm_config.kernel_config
            if getattr(kernel_config, "enable_flashinfer_autotune", None) is None:
                kernel_config.enable_flashinfer_autotune = False
                mc.logger.info_once(
                    "Mistral5: FlashInfer autotuning disabled "
                    "(pinned MoE tactics)."
                )

            model_config = vllm_config.model_config
            if model_config is None:
                return
            text_config = model_config.hf_text_config
            cache_config = vllm_config.cache_config
            if getattr(text_config, "index_topk", None):
                mc._set_deepseek_indexer_logits_dtype(vllm_config)
                # Default to fp8_ds_mla KV cache for Mistral5 DSA layers to
                # halve KV-cache footprint with matching accuracy; pass
                # --kv-cache-dtype to override.
                if cache_config.cache_dtype == "auto":
                    cache_config.cache_dtype = "fp8_ds_mla"
                    mc.logger.info_once(
                        "Using fp8_ds_mla kv-cache for Mistral5 DSA"
                    )
                user_specified_block_size = getattr(
                    cache_config, "user_specified_block_size", None
                )
                if user_specified_block_size is None:
                    # CacheConfig without the flag: 16 is the stock block size.
                    user_specified_block_size = cache_config.block_size != 16
                if not user_specified_block_size:
                    cache_config.block_size = 64

            mm_config = getattr(model_config, "multimodal_config", None)
            if (
                mm_config is not None
                and mm_config.mm_encoder_attn_backend is None
                and mc.current_platform.is_cuda()
                and mc.current_platform.is_device_capability_family(100)
            ):
                from vllm.v1.attention.backends.registry import (
                    AttentionBackendEnum,
                )

                mm_config.mm_encoder_attn_backend = (
                    AttentionBackendEnum.TORCH_SDPA
                )
                mc.logger.info_once(
                    "Mistral5: using TORCH_SDPA for ViT on Blackwell."
                )

    for architecture in (
        "Mistral5ForCausalLM",
        "Mistral5ForConditionalGeneration",
    ):
        existing = mc.MODELS_CONFIG_MAP.get(architecture)
        if existing is not None and getattr(
            existing, "_mistral5_model_config_hook", False
        ):
            continue
        mc.register_model_config(architecture, Mistral5ForCausalLMConfig)


_MISTRAL5_ORIGINAL_HF_CONFIG_OVERRIDE: Any = None


def _mistral5_hf_config_override(
    hf_config: Any, transformers_mtp_overrides: Any = None
):
    """Picklable Mistral 5 draft-config dispatch for spawned worker processes."""
    if transformers_mtp_overrides is None:
        text_config = getattr(hf_config, "text_config", hf_config)
        if getattr(text_config, "model_type", None) == "mistral5" and getattr(
            text_config, "mtp_config", None
        ):
            return get_mistral5_mtp_config(text_config)
    original = _MISTRAL5_ORIGINAL_HF_CONFIG_OVERRIDE
    if original is None:
        import vllm.config.speculative as spec_mod

        current = spec_mod.SpeculativeConfig.hf_config_override
        if current is _mistral5_hf_config_override:
            raise RuntimeError(
                "vllm_mistral5 hf_config_override called before plugin registration"
            )
        original = current
    return original(hf_config, transformers_mtp_overrides)


_mistral5_hf_config_override._mistral5_wrapped = True  # type: ignore[attr-defined]


def _install_speculative_mtp_hook() -> None:
    """Dispatch Mistral 5 checkpoints with an MTP block to the MTP draft."""
    import vllm.config.speculative as spec_mod
    global _MISTRAL5_ORIGINAL_HF_CONFIG_OVERRIDE

    speculative_config = spec_mod.SpeculativeConfig
    original = speculative_config.hf_config_override
    if getattr(original, "_mistral5_wrapped", False):
        return

    _MISTRAL5_ORIGINAL_HF_CONFIG_OVERRIDE = original
    speculative_config.hf_config_override = staticmethod(
        _mistral5_hf_config_override
    )

    # The literal is typing-only except for an alias normalization check in
    # SpeculativeConfig.__post_init__; extend it so method="mistral5_mtp"
    # normalizes to "mtp" like the other MTP aliases.
    mtp_types = getattr(spec_mod, "MTPModelTypes", None)
    if mtp_types is not None and "mistral5_mtp" not in get_args(mtp_types):
        spec_mod.MTPModelTypes = Literal[*get_args(mtp_types), "mistral5_mtp"]


def _install_breakable_cudagraph_archs() -> None:
    """Add the Mistral 5 architectures to breakable CUDA graph defaults."""
    import vllm.config.vllm as vllm_config_mod

    extra = frozenset(
        {
            "Mistral5ForCausalLM",
            "Mistral5ForConditionalGeneration",
            "Mistral5MTP",
        }
    )
    current = vllm_config_mod.DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES
    if not extra <= current:
        vllm_config_mod.DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES = (
            current | extra
        )
    default_fn = getattr(
        vllm_config_mod, "default_breakable_cudagraph_architectures", None
    )
    if default_fn is not None and hasattr(default_fn, "cache_clear"):
        default_fn.cache_clear()


def _install_attention_op() -> None:
    """Register the Mistral 5 GDP attention op as a splitting op."""
    import vllm.config.compilation as compilation_mod

    attention_ops = compilation_mod.CompilationConfig._attention_ops
    if "vllm::mistral5_gdp_attention" not in attention_ops:
        attention_ops.append("vllm::mistral5_gdp_attention")


def _install_draft_max_model_len_hook() -> None:
    """Size the draft model's max_model_len like upstream Mistral 5."""
    from vllm.v1.worker.gpu.spec_decode import speculator_config as sc

    speculator_cls = sc.DraftModelSpeculatorConfig
    original = speculator_cls.configure
    original_func = getattr(original, "__func__", original)
    if getattr(original_func, "_mistral5_wrapped", False):
        return

    def configure(cls: Any, spec: Any) -> None:
        target_cfg = getattr(spec, "target_model_config", None)
        target_hf = getattr(target_cfg, "hf_config", None)
        target_text = getattr(target_hf, "text_config", target_hf)
        if getattr(target_text, "model_type", None) not in (
            "mistral5",
            "mistral5_mtp",
        ):
            return original_func(cls, spec)

        from vllm.config.speculative import SpeculativeConfig

        original_helper = (
            SpeculativeConfig._maybe_override_draft_max_model_len
        )
        original_resolve = sc._resolve_checkpoint_config_class
        resolved: dict[str, Any] = {}

        def resolve(spec_config: Any, configured_cls: Any) -> Any:
            config_cls = original_resolve(spec_config, configured_cls)
            resolved["config_cls"] = config_cls
            return config_cls

        def helper(
            speculative_max_model_len: int | None,
            draft_max_model_len: int,
            target_max_model_len: int,
        ) -> int:
            prev_draft_max_model_len = spec.draft_model_config.max_model_len
            config_cls = resolved.get("config_cls")
            if config_cls is None:
                config_cls = original_resolve(spec, cls)
            if config_cls.shares_target_positions:
                # Size draft layers (e.g. the sparse indexer's logits and
                # top-k buffers) for every position max_model_len lets the
                # draft take.
                draft_max_model_len = (
                    config_cls(spec).max_model_len
                    or spec.target_model_config.max_model_len
                )
            result = original_helper(
                speculative_max_model_len,
                draft_max_model_len,
                target_max_model_len,
            )
            if spec.max_model_len is None and result > prev_draft_max_model_len:
                logger.info(
                    "Overriding draft model max model len from %d to %d",
                    prev_draft_max_model_len,
                    result,
                )
            return result

        from pathlib import Path

        target_config = spec.target_model_config
        saved_config_format = target_config.config_format
        switched_config_format = False
        if (
            saved_config_format == "mistral"
            and isinstance(spec.model, (str, Path))
            and Path(spec.model).is_dir()
            and (Path(spec.model) / "config.json").is_file()
            and not (Path(spec.model) / "params.json").is_file()
        ):
            # The target uses --config-format mistral; a HF-format draft
            # draft checkpoint must load its own config.json instead.
            target_config.config_format = "auto"
            switched_config_format = True
        sc._resolve_checkpoint_config_class = resolve
        SpeculativeConfig._maybe_override_draft_max_model_len = staticmethod(
            helper
        )
        try:
            return original_func(cls, spec)
        finally:
            sc._resolve_checkpoint_config_class = original_resolve
            SpeculativeConfig._maybe_override_draft_max_model_len = staticmethod(
                original_helper
            )
            if switched_config_format:
                target_config.config_format = saved_config_format

    configure._mistral5_wrapped = True
    speculator_cls.configure = classmethod(configure)


def apply() -> None:
    """Install all Mistral 5 config hooks once."""
    global _APPLIED
    if _APPLIED:
        return
    _APPLIED = True
    _install_mistral_config_handlers()
    _install_model_config_hook()
    _install_speculative_mtp_hook()
    _install_breakable_cudagraph_archs()
    _install_attention_op()
    _install_draft_max_model_len_hook()
    from vllm_mistral5.pack_config import install as _install_pack_config
    _install_pack_config()
