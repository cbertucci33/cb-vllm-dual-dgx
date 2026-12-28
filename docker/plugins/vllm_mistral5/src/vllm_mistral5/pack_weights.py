# SPDX-License-Identifier: Apache-2.0
"""Weight-name bridge for native-layout (exllamav3 streamer) Mistral 5 packs.

The pack is block-indexed under ``model.language_model.layers.<block>.*`` with
native submodule names (``mixer``/``ffn``/``ffn_connection``/``vision_tower``)
and EXL3 tensor suffixes (``.trellis``/``.suh``/``.svh``/``.mul1``).  The
training-format Mistral checkpoint uses sublayer indices and consolidated
names instead, so this maps native names onto the module tree that
``Mistral5ForConditionalGeneration`` (Pixtral wrapper + ``Mistral5ForCausalLM``)
loads.
"""

from __future__ import annotations

import re

__all__ = [
    "is_native_pack_config",
    "map_native_pack_mtp_name",
    "map_native_pack_weight_name",
    "native_pack_ledger_sources",
]

_LAYER_RE = re.compile(r"^model\.language_model\.layers\.(\d+)\.(.+)$")
_EXPERT_RE = re.compile(r"^ffn\.experts\.(\d+)\.(w1|w2)\.(.+)$")

_MIXER_MAP = {
    "q_proj.": "self_attn.wq.",
    "k_proj.": "self_attn.wk.",
    "v_proj.": "self_attn.wv.",
    "o_gate_proj.": "self_attn.wo_gate.",
    "o_proj.": "self_attn.o_proj.",
    "decay_proj.": "self_attn.w_decay.",
    "beta_proj.": "self_attn.w_beta.",
    "conv1d.": "self_attn.conv1d.",
    "o_norm.": "self_attn.o_norm.",
    "A_log": "self_attn.A_log",
    "dt_bias": "self_attn.dt_bias",
    "indexer_weights_proj.": "self_attn.indexer.weights_proj.",
    "indexer_wk.": "self_attn.indexer.wk.",
    "indexer_wq_b.": "self_attn.indexer.wq_b.",
    "indexer_k_norm.": "self_attn.indexer.k_norm.",
    "indexer_q_input_norm.": "self_attn.indexer.q_input_norm.",
}

_FFN_PREFIX_MAP = (
    ("ffn.w1.", "mlp.w1."),
    ("ffn.w2.", "mlp.w2."),
    ("ffn.shared_w1.", "mlp.shared_experts.w1."),
    ("ffn.shared_w2.", "mlp.shared_experts.w2."),
    ("ffn.gate.", "mlp.gate."),
    ("ffn.router_biases", "mlp.router_biases"),
    ("ffn.routed_expert_down_proj.", "mlp.routed_expert_down_proj."),
    ("ffn.routed_expert_up_proj.", "mlp.routed_expert_up_proj."),
    ("ffn.routed_expert_norm.", "mlp.routed_expert_norm."),
    ("ffn.shortcut_moe_pre_norm.", "mlp.shortcut_norm."),
    ("ffn.shortcut_moe_reader.", "mlp.shortcut_wide_residual."),
    ("ffn_connection.", "ffn_wide_residual."),
    ("attention_connection.", "attention_wide_residual."),
    ("attention_norm.", "input_layernorm."),
    ("ffn_norm.", "post_attention_layernorm."),
)

_VISION_MAP = {
    "model.vision_tower.ln_pre.": "vision_encoder.ln_pre.",
    "model.vision_tower.patch_conv.": "vision_encoder.patch_conv.",
    "model.vision_tower.layers.": "vision_encoder.transformer.layers.",
    "model.multi_modal_projector.patch_merger.": "patch_merger.merging_layer.",
    "model.multi_modal_projector.pre_mm_projector_norm.": (
        "pre_mm_projector_norm."
    ),
    "model.multi_modal_projector.w_in.": "vision_language_adapter.w_in.",
    "model.multi_modal_projector.w_out.": "vision_language_adapter.w_out.",
}

_TOP_PREFIX_MAP = (
    ("model.language_model.embed_tokens.", "language_model.model.embed_tokens."),
    (
        "model.language_model.wide_residual_readout.",
        "language_model.model.wide_residual_readout.",
    ),
    ("model.language_model.norm.", "language_model.model.norm."),
)


def is_native_pack_config(config: object) -> bool:
    from vllm_mistral5.pack_config import _PACK_MODEL_TYPE

    return getattr(config, "model_type", None) == _PACK_MODEL_TYPE


def _map_layer_rest(rest: str) -> str | None:
    match = _EXPERT_RE.match(rest)
    if match is not None:
        expert, proj, suffix = match.groups()
        return f"mlp.experts.{expert}.{proj}.{suffix}"
    if rest.startswith("mixer."):
        sub = rest[len("mixer.") :]
        for prefix, target in _MIXER_MAP.items():
            if sub.startswith(prefix):
                return target + sub[len(prefix) :]
        return None
    for prefix, target in _FFN_PREFIX_MAP:
        if rest.startswith(prefix):
            suffix = rest[len(prefix) :]
            if target in ("ffn_wide_residual.", "attention_wide_residual."):
                for role in ("writer.", "reader.", "writer.discount."):
                    if suffix.startswith(role):
                        suffix = suffix[len(role) :]
                        break
            return target + suffix
    if rest == "attention_connection":
        return "attention_wide_residual"
    if rest == "ffn_connection":
        return "ffn_wide_residual"
    return None


def map_native_pack_weight_name(name: str) -> str | None:
    """Map one native pack tensor name to the target loader name.

    Returns ``None`` for tensors that belong to the MTP heads (loaded
    separately with the draft model) and for unknown names.
    """
    if name.startswith("mtp."):
        return None
    for prefix, target in _TOP_PREFIX_MAP:
        if name.startswith(prefix):
            return target + name[len(prefix) :]
    if name.startswith("lm_head."):
        return name
    for prefix, target in _VISION_MAP.items():
        if name.startswith(prefix):
            return target + name[len(prefix) :]
    match = _LAYER_RE.match(name)
    if match is not None:
        block, rest = match.groups()
        mapped = _map_layer_rest(rest)
        if mapped is None:
            return None
        return f"language_model.model.layers.{block}.{mapped}"
    return None


# Reverse mapping for EXL3 ledger coverage (target module prefix ->
# native ledger prefixes).  The exl3 plugin asks for target module prefixes
# after stripping the leading ``language_model.``.
_MTP_NATIVE_LAYER_RE = re.compile(r"^mtp\.layers\.(\d+)\.(.+)$")


def map_native_pack_mtp_name(name: str) -> str | None:
    """Map a native-pack MTP tensor to the consolidated ``mtp_*`` layout."""
    if not name.startswith("mtp."):
        return None
    if name.startswith("mtp.fc."):
        return "mtp_linear." + name[len("mtp.fc.") :]
    if name.startswith("mtp.pre_fc_norm_embedding."):
        return "mtp_norm_e." + name[len("mtp.pre_fc_norm_embedding.") :]
    if name.startswith("mtp.pre_fc_norm_hidden."):
        return "mtp_norm_h." + name[len("mtp.pre_fc_norm_hidden.") :]
    if name.startswith("mtp.norm."):
        return "mtp_norm." + name[len("mtp.norm.") :]
    match = _MTP_NATIVE_LAYER_RE.match(name)
    if match is None:
        return None
    mapped = _map_layer_rest(match.group(2))
    if mapped is None:
        return None
    return f"mtp_layers.{match.group(1)}.{mapped}"


def native_pack_ledger_sources(prefix: str) -> list[str] | None:
    """Return native ledger prefixes for a target module prefix, if known."""
    if prefix == "lm_head":
        return ["lm_head"]
    match = re.match(r"^model\.layers\.(\d+)\.(.+)$", prefix)
    if match is None:
        return None
    block, rest = match.groups()
    native = f"model.language_model.layers.{block}."
    if rest == "self_attn.wqkv_gate":
        return [
            native + "mixer.q_proj",
            native + "mixer.k_proj",
            native + "mixer.v_proj",
            native + "mixer.o_gate_proj",
        ]
    if rest == "self_attn.o_proj":
        return [native + "mixer.o_proj"]
    if rest == "self_attn.conv1d":
        return [native + "mixer.conv1d"]
    if rest == "self_attn.w_decay_beta":
        return [native + "mixer.decay_proj", native + "mixer.beta_proj"]
    if rest == "self_attn.qkv_proj":
        return [
            native + "mixer.q_proj",
            native + "mixer.k_proj",
            native + "mixer.v_proj",
        ]
    if rest == "mlp.w1":
        return [native + "ffn.w1"]
    if rest == "mlp.w2":
        return [native + "ffn.w2"]
    if rest == "mlp.shared_experts.w1":
        return [native + "ffn.shared_w1"]
    if rest == "mlp.shared_experts.w2":
        return [native + "ffn.shared_w2"]
    if rest == "mlp.routed_expert_down_proj":
        return [native + "ffn.routed_expert_down_proj"]
    if rest == "mlp.routed_expert_up_proj":
        return [native + "ffn.routed_expert_up_proj"]
    if rest == "self_attn.indexer.wk_weights_proj":
        return [
            native + "mixer.indexer_wk",
            native + "mixer.indexer_weights_proj",
        ]
    if rest == "self_attn.indexer.wq_b":
        return [native + "mixer.indexer_wq_b"]
    return [native + rest.replace("self_attn.", "mixer.", 1)]
