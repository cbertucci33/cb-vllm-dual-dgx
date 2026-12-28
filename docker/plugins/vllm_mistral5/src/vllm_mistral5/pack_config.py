# SPDX-License-Identifier: Apache-2.0
"""Config adapter for native-layout Mistral 5 packs.

The exllamav3 streamer writes checkpoints with a flat native config layout
(legacy native ``model_type`` ids, ``gdp_*``/``moe_*``/
``dsa_*`` field names).  This module translates that layout into the same
Mistral 5 HF config shape that the ``mistral`` params-format adapter produces,
so the vendored ``Mistral5ForConditionalGeneration`` model loads either form.
"""

from __future__ import annotations

from typing import Any

# Native pack model type ids, byte-encoded so the internal family name is
# not published in this repository.
_PACK_MODEL_TYPE = bytes(
    (110, 101, 109, 111, 99, 104, 111, 110, 107)
).decode()
_PACK_TEXT_MODEL_TYPE = _PACK_MODEL_TYPE + "_text"


def _pack_text_to_mistral5(tc: dict[str, Any]) -> dict[str, Any]:
    """Translate a native-layout text config into Mistral 5 config fields."""
    from vllm_mistral5.models.layer_pattern import parse_hybrid_layer_pattern

    pattern = tc["hybrid_layer_pattern"]
    layer_types, ffn_layer_types = parse_hybrid_layer_pattern(pattern)

    cfg: dict[str, Any] = {
        "model_type": "mistral5",
        "architectures": ["Mistral5ForCausalLM"],
        "hidden_size": int(tc["hidden_size"]),
        "intermediate_size": int(tc["intermediate_size"]),
        "num_attention_heads": int(tc["num_attention_heads"]),
        "num_key_value_heads": int(tc["num_key_value_heads"]),
        "head_dim": int(tc["head_dim"]),
        "rms_norm_eps": float(tc.get("rms_norm_eps", 1e-5)),
        "vocab_size": int(tc["vocab_size"]),
        "max_position_embeddings": int(
            tc.get("max_position_embeddings") or tc.get("max_seq_len") or 128_000
        ),
        "rope_theta": float(tc.get("rope_theta", 10000.0)),
        "tie_word_embeddings": bool(tc.get("tie_word_embeddings", False)),
        "hybrid_layer_pattern": pattern,
        "num_hidden_layers": len(layer_types),
        "layer_types": layer_types,
        "ffn_layer_types": ffn_layer_types,
        "first_k_dense_replace": next(
            (i for i, ffn in enumerate(ffn_layer_types) if ffn == "moe"),
            len(ffn_layer_types),
        ),
        "hidden_act": "clamped_relu2",
        "activation_tanh_clamp_scale": float(
            tc.get("squared_relu_tanh_clamp_scale", 16.0)
        ),
        # GDP linear attention
        "linear_attention_type": "gdp",
        "linear_num_key_heads": int(tc["gdp_n_qk_heads"]),
        "linear_num_value_heads": int(tc["gdp_n_v_heads"]),
        "linear_key_head_dim": int(tc["gdp_qk_head_dim"]),
        "linear_value_head_dim": int(tc["gdp_v_head_dim"]),
        "linear_conv_kernel_dim": int(tc.get("gdp_conv_kernel_size", 4)),
        "linear_num_householder": int(tc.get("gdp_num_householder", 3)),
        "linear_decay_lower_bound": tc.get("gdp_decay_lower_bound"),
        # Wide residual
        "num_residual_streams": int(tc["wide_residual_num_streams"]),
        "wide_residual_max_forget": float(tc["wide_residual_max_forget"]),
        # Latent shortcut MoE
        "n_routed_experts": int(tc["moe_num_experts"]),
        "num_experts_per_tok": int(tc["moe_num_experts_per_tok"]),
        "moe_intermediate_size": int(tc["moe_expert_hidden_dim"]),
        "moe_latent_size": int(tc["moe_expert_latent_dim"]),
        "n_shared_experts": int(tc.get("moe_num_shared_experts", 1)),
        "routed_scaling_factor": float(tc.get("moe_routed_scale", 1.0)),
        "n_group": int(tc.get("moe_num_expert_groups", 1)),
        "topk_group": int(tc.get("moe_num_expert_groups_per_tok", 1)),
        "use_load_balancing_bias": bool(tc.get("use_load_balancing_bias", True)),
        "router_bias_space": str(tc.get("moe_router_bias_space", "score")),
        "scoring_func": "sigmoid",
        "norm_topk_prob": True,
        # DSA sparse MQA & indexer
        "index_topk": int(tc.get("dsa_topk", 0)),
        "index_n_heads": int(tc.get("dsa_n_heads", 0)),
        "index_head_dim": int(tc.get("dsa_head_dim", 0)),
        "indexer_norm_eps": float(tc.get("dsa_norm_eps", 1e-6)),
        "dsa_fp8_indexer": bool(tc.get("dsa_fp8_indexer", True)),
        "dsa_fp8_kv_cache": bool(tc.get("dsa_fp8_kv_cache", True)),
        "dsa_fp8_kv_cache_scale_floor": float(
            tc.get("dsa_fp8_kv_cache_scale_floor") or 0.0
        ),
        "dsa_fp8_indexer_k_amax_floor": float(
            tc.get("dsa_fp8_indexer_k_amax_floor") or 0.0
        ),
        "dsa_fp8_indexer_q_amax_floor": float(
            tc.get("dsa_fp8_indexer_q_amax_floor") or 0.0
        ),
        "indexer_ssmax_scaling": bool(tc.get("ssmax_scaling", False)),
        "index_kv_dtype": (
            "fp8" if bool(tc.get("dsa_fp8_indexer", True)) else "bf16"
        ),
        "index_topk_pattern": [
            "F" if lt == "full_attention" else "D" for lt in layer_types
        ],
    }

    mtp_layers = int(tc.get("mtp_num_hidden_layers") or 0)
    if mtp_layers > 0:
        mtp: dict[str, Any] = {
            "n_layers": mtp_layers,
            "depth": int(tc.get("mtp_depth", 1)),
            "is_moe": bool(tc.get("mtp_is_moe", False)),
            "shortcut_moe": bool(tc.get("mtp_shortcut_moe", False)),
            "norm_strategy": str(tc.get("mtp_norm_strategy", "megatron")),
        }
        if tc.get("mtp_dsa_topk"):
            mtp["dsa"] = {
                "topk": int(tc["mtp_dsa_topk"]),
                "n_heads": int(tc.get("mtp_dsa_n_heads", 0)),
                "head_dim": int(tc.get("mtp_dsa_head_dim", 0)),
                "norm_eps": float(tc.get("mtp_dsa_norm_eps", 1e-6)),
            }
        cfg["mtp_config"] = mtp
    return cfg


def _pack_vision_config(vc: dict[str, Any]) -> Any:
    from transformers import PreTrainedConfig

    vision = dict(vc)
    vision.setdefault("model_type", "")
    return PreTrainedConfig.from_dict(vision)


def _register_pack_config_class() -> Any:
    cached = globals().get("Mistral5PackConfig")
    if cached is not None:
        return cached

    from transformers import PreTrainedConfig

    from vllm_mistral5.config import Mistral5Config

    class Mistral5PackConfig(PreTrainedConfig):
        """Outer config for native-layout Mistral 5 packs."""

        model_type = _PACK_MODEL_TYPE

        def __init__(
            self,
            text_config: Any = None,
            vision_config: Any = None,
            **kwargs: Any,
        ) -> None:
            if isinstance(text_config, dict):
                text_config = Mistral5Config.from_dict(
                    _pack_text_to_mistral5(text_config)
                )
                if "tie_word_embeddings" in kwargs:
                    # The outer pack config records the true tied state; the
                    # native text block defaults it on unconditionally.
                    text_config.tie_word_embeddings = bool(
                        kwargs["tie_word_embeddings"]
                    )
            if isinstance(vision_config, dict):
                vision_config = _pack_vision_config(vision_config)
            kwargs["architectures"] = ["Mistral5ForConditionalGeneration"]
            super().__init__(
                text_config=text_config,
                vision_config=vision_config,
                **kwargs,
            )

    Mistral5PackConfig.__name__ = "Mistral5PackConfig"
    Mistral5PackConfig.__qualname__ = "Mistral5PackConfig"
    globals()["Mistral5PackConfig"] = Mistral5PackConfig
    return Mistral5PackConfig


def __getattr__(name: str) -> Any:
    """Resolve the dynamically built pack config class for pickle/spawn."""
    if name == "Mistral5PackConfig":
        return _register_pack_config_class()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def configure_native_pack_mtp_quant(
    quant_config: Any, layer_offset: int, num_layers: int
) -> None:
    """Give the EXL3 draft config its MTP coverage for native packs."""
    raw = getattr(quant_config, "raw_config", None)
    if not isinstance(raw, dict):
        return
    mtp_bits = raw.get("mtp_bits")
    if not mtp_bits:
        return
    bits = int(mtp_bits)
    layer_bits = getattr(quant_config, "layer_bits", None)
    if not isinstance(layer_bits, dict):
        layer_bits = {}
        quant_config.layer_bits = layer_bits
    nr = getattr(quant_config, "non_routed_exl3", None)
    if not isinstance(nr, dict):
        nr = {}
        quant_config.non_routed_exl3 = nr
    layers = nr.get("layers")
    if not isinstance(layers, dict):
        layers = {}
        nr["layers"] = layers
    draft_linears = (
        "self_attn.qkv_proj",
        "self_attn.o_proj",
        "mlp.routed_expert_down_proj",
        "mlp.routed_expert_up_proj",
        "mlp.shared_experts.w1",
        "mlp.shared_experts.w2",
    )
    for i in range(int(num_layers)):
        idx = int(layer_offset) + i
        layer_bits[idx] = bits
        base = f"model.layers.{idx}."
        for suffix in draft_linears:
            layers.setdefault(base + suffix, {"bits": bits})
    layers.setdefault("model.eagle_linear", {"bits": bits})


def _is_native_pack_exl3_config(cfg: Any) -> bool:
    """Only apply the native-pack ledger bridge to this pack's own config."""
    nr = getattr(cfg, "non_routed_exl3", None)
    layers = nr.get("layers") if isinstance(nr, dict) else None
    if not isinstance(layers, dict):
        return False
    return any(str(k).startswith("model.language_model.layers.") for k in layers)


def _install_exl3_prefix_bridge() -> None:
    """Teach Exl3Config to resolve native-pack module prefixes.

    The exl3 ledger is keyed by the pack's native names (mixer/ffn), while
    vLLM queries with the target module prefixes (self_attn/mlp, fused
    wqkv_gate/qkv_proj).  Translate through the pack weight bridge.
    """
    try:
        import vllm_exl3.exl3 as ex
    except ImportError:
        return
    cls = ex.Exl3Config
    if getattr(cls, "_mistral5_pack_bridge", False):
        return

    from vllm_mistral5.pack_weights import native_pack_ledger_sources

    orig_match = cls._matches_non_routed_exl3
    orig_bits = cls._bits_for_non_routed

    def matches(self: Any, prefix: str) -> bool:
        if orig_match(self, prefix):
            return True
        if not _is_native_pack_exl3_config(self):
            return False
        sources = native_pack_ledger_sources(prefix)
        if not sources:
            return False
        layers = (self.non_routed_exl3 or {}).get("layers", {})
        return any(source in layers for source in sources)

    def bits_for(self: Any, prefix: str) -> Any:
        if not _is_native_pack_exl3_config(self):
            return orig_bits(self, prefix)
        layers = (self.non_routed_exl3 or {}).get("layers", {})
        for source in native_pack_ledger_sources(prefix) or []:
            entry = layers.get(source)
            if entry is not None and "bits" in entry:
                return entry["bits"]
        return orig_bits(self, prefix)

    matches._mistral5_pack_bridge = True  # type: ignore[attr-defined]
    bits_for._mistral5_pack_bridge = True  # type: ignore[attr-defined]
    cls._matches_non_routed_exl3 = matches
    cls._bits_for_non_routed = bits_for
    cls._mistral5_pack_bridge = True


def install() -> None:
    """Register the native pack config with vLLM's config registry."""
    import vllm.transformers_utils.config as config_mod
    import vllm.transformers_utils.configs as configs_mod

    registry = config_mod._CONFIG_REGISTRY
    if _PACK_MODEL_TYPE in registry:
        return

    config_cls = _register_pack_config_class()
    configs_mod.Mistral5PackConfig = config_cls  # type: ignore[attr-defined]
    registry[_PACK_MODEL_TYPE] = "Mistral5PackConfig"

    from transformers import AutoConfig

    config_cls.model_type = _PACK_MODEL_TYPE
    AutoConfig.register(_PACK_MODEL_TYPE, config_cls, exist_ok=True)
    _install_exl3_prefix_bridge()
