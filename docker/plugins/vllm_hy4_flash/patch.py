# SPDX-License-Identifier: Apache-2.0
"""Architecture-gated Hy4 Flash EXL3 / DFly compatibility hooks.

Ported from the pre-restore fix (commit 4a02cd6c1f): EXL3 routed-expert
component loading in HYV4FlashModelMixin and EXL3 target acceptance in DFly.
Only hy_v4_flash / hy_v4 model classes are touched and register() is gated.
"""

from __future__ import annotations

from typing import Any

import regex as re

from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.utils import is_pp_missing_parameter
from vllm.models.hy_v4.dfly_config import _validate_dfly_quantization
from vllm.models.hy_v4.weight_utils import HYV4_WEIGHTS_MAPPER
from vllm.transformers_utils.repo_utils import get_hf_file_to_dict
from vllm.v1.worker.gpu.spec_decode.dfly.config import DFlySpeculatorConfig

_APPLIED = False

_EXPERT_WEIGHT = re.compile(
    r"(.*)\.experts\.(?:(\d+)\.)?(gate_proj|up_proj|down_proj|gate_up_proj)"
    r"(\.weight(?:_packed|_scale(?:_inv|_2)?)?|\.input_scale|_scale(?:_inv)?)?"
)
_EXL3_EXPERT_WEIGHT = re.compile(
    r"(.*\.experts)\.(\d+)\.(gate_proj|up_proj|down_proj)"
    r"\.(trellis|suh|svh|su|sv|mcg|mul1)"
)
_EXL3_PROJECTIONS = {
    "gate_proj": ("w13", "w1"),
    "up_proj": ("w13", "w3"),
    "down_proj": ("w2", "w2"),
}


def _validate_dfly_exl3_target(target: object) -> None:
    quant_config = target.model_arch_config.quantization_config
    if not isinstance(quant_config, dict):
        raise ValueError("DFly EXL3 target requires a checkpoint quantization_config")
    if quant_config.get("quant_method") != "exl3":
        raise ValueError(
            "DFly EXL3 target requires quant_method='exl3', got "
            f"{quant_config.get('quant_method')!r}"
        )
    storage = quant_config.get("tensor_storage") or {}
    if not storage:
        detail = get_hf_file_to_dict(
            "quantization_config.json",
            target.model,
            revision=getattr(target.hf_config, "_commit_hash", None),
        )
        if isinstance(detail, dict):
            storage = detail.get("tensor_storage") or {}
    if not storage:
        raise ValueError("DFly EXL3 target requires a non-empty tensor_storage map")
    stray = sorted(name for name in storage if ".mlp.experts." not in name)
    if stray:
        raise ValueError(
            "DFly EXL3 targets may quantize only routed experts; the checkpoint "
            f"quantizes {len(stray)} other tensors, e.g. {', '.join(stray[:4])}"
        )



def _patched_load_weights(self, weights) -> set[str]:
    parameters = dict(self.named_parameters())
    expert_mapping = {
        weight_name: (param_name, expert_id, shard)
        for param_name, weight_name, expert_id, shard in self.get_expert_mapping()
    }
    exl3_lookup: dict[tuple[str, str], Any] = {}
    for param_name, param in parameters.items():
        if getattr(param, "exl3_tensors", None) is None:
            continue
        head, _, component = param_name.rpartition(".")
        if head.startswith("layers."):
            exl3_lookup[(head.split(".")[1], component)] = param
    loaded: set[str] = set()
    for name, value in HYV4_WEIGHTS_MAPPER.apply(weights):
        if is_pp_missing_parameter(name, self):
            continue
        engram = re.fullmatch(r"layers\.(\d+)\.engram_layer\.(.+)", name)
        if engram is not None:
            assert self.engram_hash is not None
            layer, leaf = engram.groups()
            if int(layer) + 1 not in (self.config.engram_layer_ids or ()):
                raise ValueError(f"Undeclared Engram checkpoint weight: {name}")
            if leaf == "lookup_table":
                self._record_part(name, None)
                self.engram_hash.load_lookup(value)
                continue
            filled = self.layers[int(layer)].engram_layer.load_weight(leaf, value)
            if filled is not None:
                local_name, part = filled
                target = f"layers.{layer}.engram_layer.{local_name}"
                self._record_part(target, part)
                loaded.add(target)
            continue
        exl3 = _EXL3_EXPERT_WEIGHT.fullmatch(name)
        if exl3 is not None:
            prefix, expert_id, projection, leaf = exl3.groups()
            group, shard = _EXL3_PROJECTIONS[projection]
            layer_id = prefix.split(".")[1]
            parameter = exl3_lookup.get((layer_id, f"{group}_{leaf}"))
            target = f"{prefix}.{group}_{leaf}"
            if parameter is None:
                raise ValueError(
                    f"Unknown Flash EXL3 expert weight: {name} "
                    f"(layer {layer_id}, {group}_{leaf} missing)"
                )
            success = parameter.weight_loader(
                parameter,
                value,
                name,
                shard_id=shard,
                expert_id=int(expert_id),
                return_success=True,
            )
            if success:
                self._record_part(target, (int(expert_id), shard))
                loaded.add(target)
            continue
        expert = _EXPERT_WEIGHT.fullmatch(name)
        if expert:
            prefix, expert_id, projection, suffix = expert.groups()
            projections = (
                ("gate_proj", "up_proj")
                if projection == "gate_up_proj"
                else (projection,)
            )
            suffix = (suffix or "").removeprefix(".weight")
            if expert_id is None:
                if value.ndim != 3 or value.shape[0] != self.config.num_experts:
                    raise ValueError(
                        f"Invalid packed expert shape for {name}: {value.shape}"
                    )
                expert_ids = list(range(self.config.num_experts))
            else:
                expert_ids = [int(expert_id)]
            for index in expert_ids:
                if not 0 <= index < self.config.num_experts:
                    raise ValueError(f"Expert index out of range: {name}")
                tensor = value[index] if expert_id is None else value
                # A per-tensor NVFP4 scale is a scalar: one projection takes it all
                pieces = (
                    (tensor,)
                    if len(projections) == 1
                    else tensor.chunk(len(projections), dim=-2)
                )
                for projection, piece in zip(projections, pieces):
                    param_name, mapped_expert, shard = expert_mapping[
                        f"experts.{index}.{projection}."
                    ]
                    # ModelOpt NVFP4: weight_scale_2 and input_scale per expert
                    leaf = (
                        "input_scale"
                        if suffix == ".input_scale"
                        else f"weight{suffix}"
                    )
                    target = f"{prefix}.{param_name}{leaf}"
                    if target not in parameters:
                        raise ValueError(f"Unknown Flash expert weight: {name}")
                    parameter = parameters[target]
                    success = parameter.weight_loader(
                        parameter,
                        piece,
                        target,
                        shard_id=shard,
                        expert_id=mapped_expert,
                        return_success=True,
                    )
                    if success:
                        self._record_part(target, (mapped_expert, shard))
                        loaded.add(target)
            continue
        if name not in parameters:
            raise ValueError(f"Unknown Flash checkpoint weight: {name}")
        parameter = parameters[name]
        weight_shard = getattr(value, "shard_id", None)
        self._record_part(name, weight_shard)
        loader: Any = getattr(parameter, "weight_loader", default_weight_loader)
        if weight_shard is None:
            loader(parameter, value)
        else:
            loader(parameter, value, weight_shard)
        loaded.add(name)
    return loaded


def _patched_adapt_draft_model_config(cls, spec) -> None:
    target = spec.target_model_config
    draft = spec.draft_model_config
    draft.model_weights = target.model_weights
    config = draft.hf_config
    if config.model_type != "hy_v4_dfly":
        raise ValueError("method='dfly' requires a HYV4 DFly checkpoint")
    if target.hf_text_config.model_type != cls.target_model_type:
        raise ValueError(f"DFly requires a {cls.target_model_type} target model")
    if str(target.dtype) != "torch.bfloat16":
        raise ValueError("DFly requires a BF16 target dtype")
    checkpoint_quantized = target.quantization in ("fp8", "compressed-tensors")
    exl3_quantized = target.quantization == "exl3"
    if checkpoint_quantized:
        _validate_dfly_quantization(target.model_arch_config.quantization_config)
    elif exl3_quantized:
        _validate_dfly_exl3_target(target)
    elif target.quantization is not None:
        from vllm.config.quantization import QuantizationConfigArgs, QuantSpec
        from vllm.model_executor.layers.quantization.utils.quant_utils import (
            kFp8Static128BlockSym,
        )

        quantization_config = target.quantization_config
        if isinstance(quantization_config, dict):
            quantization_config = QuantizationConfigArgs(**quantization_config)
        if target.quantization != "online" or quantization_config != (
            QuantizationConfigArgs(moe=QuantSpec(weight=kFp8Static128BlockSym))
        ):
            raise ValueError(
                "DFly supports only unquantized targets, compressed-tensors or "
                "blockwise FP8 checkpoints, or online MoE-only fp8_per_block "
                "quantization"
            )
    if checkpoint_quantized or exl3_quantized:
        if draft.quantization != target.quantization or spec.quantization not in (
            None,
            target.quantization,
        ):
            raise ValueError("DFly must use the checkpoint's quantization")
        if checkpoint_quantized:
            _validate_dfly_quantization(draft.model_arch_config.quantization_config)
        else:
            _validate_dfly_exl3_target(draft)
    elif draft.quantization is not None or spec.quantization is not None:
        raise ValueError("DFly does not support quantized draft weights")
    parallel = spec.target_parallel_config
    cls.verify_target_parallel_config(spec)
    if spec.draft_tensor_parallel_size not in (None, parallel.tensor_parallel_size):
        raise ValueError("DFly draft and target must use the same TP size")
    for size in (
        config.num_attention_heads,
        config.dfly_intermediate_size,
        config.hidden_correction_intermediate_size,
    ):
        if size is not None and size % parallel.tensor_parallel_size:
            raise ValueError(
                "DFly heads and FFN dimensions must be divisible by TP"
            )
    for field in ("vocab_size", "hidden_size", "kv_lora_rank", "qk_rope_head_dim"):
        if getattr(config, field) != getattr(target.hf_text_config, field):
            raise ValueError(f"DFly and target must have the same {field}")
    if config.target_hidden_size != target.get_hidden_size():
        raise ValueError("DFly target_hidden_size disagrees with the target")
    if config.target_index_topk != target.hf_text_config.index_topk:
        raise ValueError("DFly target_index_topk disagrees with the target")
    if config.rope_parameters != cls.target_rope_parameters(
        target.hf_text_config, config
    ):
        raise ValueError("DFly and target must use identical RoPE parameters")
    layers = target.hf_text_config.num_hidden_layers
    if config.target_num_hidden_layers not in (None, layers):
        raise ValueError("DFly target_num_hidden_layers disagrees with the target")
    indices = config.target_index_layer
    if isinstance(indices, int) and not isinstance(indices, bool):
        indices = [indices] * config.num_hidden_layers
    for name, selected in (
        ("target_index_layer", indices),
        ("target_kv_layers", config.target_kv_layers),
    ):
        if (
            not isinstance(selected, list)
            or len(selected) != config.num_hidden_layers
            or any(type(i) is not int or not 1 <= i < layers for i in selected)
        ):
            raise ValueError(
                f"DFly {name} needs one valid target layer per draft layer"
            )
    if len(set(config.target_kv_layers)) != config.num_hidden_layers:
        raise ValueError("DFly requires distinct target KV layers")
    config.target_index_layer = indices
    DFlySpeculatorConfig.adapt_draft_model_config(spec)


def _patched_verify_loaded_parts(self) -> None:
    for layer_id in self.local_engram_layer_ids:
        prefix = f"layers.{layer_id - 1}.engram_layer."
        required = {
            prefix + "lookup_table",
            prefix + "multi_head_embedding.embedding.weight",
        }
        embedding = self.layers[layer_id - 1].engram_layer.multi_head_embedding
        if embedding.fp8:
            required.add(prefix + "multi_head_embedding.embedding.weight_scale_inv")
        missing = required - self.loaded_parts.keys()
        if missing:
            raise ValueError(
                f"Missing Engram checkpoint weights: {sorted(missing)}"
            )
    for name, parts in self.loaded_parts.items():
        if None in parts:
            continue
        module_name, _, leaf = name.rpartition(".")
        module = self.get_submodule(module_name)
        expected: set[Any]
        if leaf.startswith(("w13_", "w2_")):
            expert_map = module.expert_map_manager.expert_map
            local_ids = (
                range(self.config.num_experts)
                if expert_map is None
                else (expert_map >= 0).nonzero().flatten().tolist()
            )
            shards = ("w1", "w3") if leaf.startswith("w13_") else ("w2",)
            expected = {(i, s) for i in local_ids for s in shards}
        elif hasattr(module, "output_sizes"):
            expected = set(range(len(module.output_sizes)))
        else:
            # Engram stacks one checkpoint tensor per parameter row.
            expected = set(range(getattr(module, leaf).shape[0]))
        # NVFP4 per-tensor scales (input_scale, weight_scale_2) also load
        # for experts another expert-parallel rank owns.
        per_tensor = leaf.endswith(("_input_scale", "_weight_scale_2"))
        if not (expected <= parts if per_tensor else parts == expected):
            raise ValueError(f"Incomplete Flash checkpoint shards: {name}")


def apply() -> None:
    global _APPLIED
    if _APPLIED:
        return
    _APPLIED = True

    from vllm.models.hy_v4.dfly_config import HYV4DFlySpeculatorConfig
    from vllm.models.hy_v4_flash.common.model import HYV4FlashModelMixin

    HYV4FlashModelMixin.load_weights = _patched_load_weights
    HYV4FlashModelMixin.verify_loaded_parts = _patched_verify_loaded_parts
    HYV4DFlySpeculatorConfig.adapt_draft_model_config = classmethod(
        _patched_adapt_draft_model_config
    )

