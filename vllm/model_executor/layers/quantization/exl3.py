# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""EXL3 (ExLlamaV3 trellis) quantization support.

Rank-sliced routed-expert checkpoints expose the same per-expert tensors
Trellis MoE API for every supported batch shape. Generic dense and
non-rank-sliced MoE checkpoints use the bit-faithful
``exllamav3_ext.exl3_gemm`` path. Every logical checkpoint matrix is dispatched
independently: vLLM's packed QKV and gate/up modules are not treated as one
EXL3 matrix because each source matrix owns its Hadamard vectors and codebook
marker.

Both dependencies are imported lazily. Importing this module, parsing
checkpoint metadata, or compiling it with ``py_compile`` does not load either
one or initialize CUDA.
"""

from __future__ import annotations

import ctypes
import importlib
import json
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import regex as re
import torch
from transformers import PretrainedConfig

from vllm.config import get_current_vllm_config_or_none
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.fused_moe import (
    FusedMoEMethodBase,
    FusedMoEQuantConfig,
    MoEActivation,
    RoutedExperts,
)
from vllm.model_executor.layers.linear import (
    LinearBase,
    LinearMethodBase,
    QKVParallelLinear,
    ReplicatedLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from vllm.model_executor.layers.quantization.kv_cache import BaseKVCacheMethod
from vllm.model_executor.parameter import BasevLLMParameter
from vllm.transformers_utils.repo_utils import get_hf_file_to_dict

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe.runner.shared_experts import (
        SharedExperts,
    )
    from vllm.model_executor.layers.quantization import QuantizationMethods
    from vllm.model_executor.models.utils import WeightsMapper

logger = init_logger(__name__)

_MCG_SENTINEL = 0xCBAC1FED
_MUL1_SENTINEL = 0x83DCD12D
_HADAMARD_BLOCK = 128
_EXL3_EXT: Any | None = None
_NEXT_RUNTIME_SCOPE_ID = 0


# Smallest m the Trellis kernel path can service, and therefore the smallest
# row count an EXL3 rank-sliced MoE layer can be CUDA-graph captured at. A
# capture-size selector may read this to align its sizes with the backend
# instead of failing at capture time.
# Target execution also reaches m=1..3 during profiling and small-batch decode.
# Keep every supported row count on the native path by default; operators may
# still raise the threshold explicitly as a diagnostic kill switch.
def _load_exl3_ext() -> Any:
    """Load the existing ExLlamaV3 extension only from an actual CUDA call."""

    global _EXL3_EXT
    if _EXL3_EXT is not None:
        return _EXL3_EXT

    shim = os.environ.get("VLLM_EXL3_ABI_SHIM")
    if shim:
        ctypes.CDLL(shim, mode=ctypes.RTLD_GLOBAL)

    ext_path = os.environ.get("VLLM_EXL3_EXT_PATH")
    if ext_path:
        search_dir = ext_path if os.path.isdir(ext_path) else os.path.dirname(ext_path)
        if search_dir and search_dir not in sys.path:
            sys.path.insert(0, search_dir)

    try:
        ext = importlib.import_module("exllamav3_ext")
    except Exception as exc:
        hint = (
            "Set VLLM_EXL3_EXT_PATH to the directory containing "
            "exllamav3_ext*.so (and VLLM_EXL3_ABI_SHIM when the local "
            "PyTorch ABI shim is required)."
        )
        raise RuntimeError(f"Unable to import exllamav3_ext. {hint}") from exc

    if not hasattr(ext, "exl3_gemm"):
        raise RuntimeError(
            "The imported exllamav3_ext does not export exl3_gemm; rebuild the "
            "track_a_retile extension used by this overlay."
        )
    _EXL3_EXT = ext
    return ext


@torch.library.custom_op(
    "vllm::exl3_gemm",
    mutates_args=(),
    device_types="cuda",
)
def _exl3_gemm(
    x: torch.Tensor,
    trellis: torch.Tensor,
    suh: torch.Tensor,
    svh: torch.Tensor,
    mcg: bool,
    mul1: bool,
) -> torch.Tensor:
    """Opaque torch op around the bit-faithful ExLlamaV3 dense call."""

    ext = _load_exl3_ext()
    output = torch.empty(
        (x.shape[0], trellis.shape[1] * 16),
        dtype=torch.float16,
        device=x.device,
    )
    x_had = torch.empty_like(x)
    ext.exl3_gemm(
        x,
        trellis,
        output,
        suh,
        x_had,
        svh,
        -1,
        mcg,
        mul1,
        0,
    )
    return output


@_exl3_gemm.register_fake
def _exl3_gemm_fake(
    x: torch.Tensor,
    trellis: torch.Tensor,
    suh: torch.Tensor,
    svh: torch.Tensor,
    mcg: bool,
    mul1: bool,
) -> torch.Tensor:
    del suh, svh, mcg, mul1
    return torch.empty(
        (x.shape[0], trellis.shape[1] * 16),
        dtype=torch.float16,
        device=x.device,
    )


# --- temporary diagnostics: per-module post-load tracing ---
_EXL3_TRACE_ENABLED = os.environ.get("VLLM_EXL3_TRACE") == "1"
_EXL3_TRACE_COUNT = 0

def _exl3_trace(label: str) -> None:
    global _EXL3_TRACE_COUNT
    if not _EXL3_TRACE_ENABLED:
        return
    _EXL3_TRACE_COUNT += 1
    if _EXL3_TRACE_COUNT % 250 == 0:
        logger.info("exl3 post-load: %d modules (%s)", _EXL3_TRACE_COUNT, label)

class Exl3Config(QuantizationConfig):
    """Configuration for modern and legacy EXL3 trellis checkpoints."""

    def __init__(
        self,
        bits: float | None = None,
        head_bits: float | None = None,
        codebook: str | None = None,
        version: str | None = None,
        tensor_storage: dict[str, Any] | None = None,
        prefix_aliases: dict[str, str] | None = None,
    ) -> None:
        super().__init__()
        self.bits = bits
        self.head_bits = head_bits
        self.codebook = codebook
        self.version = version
        self.tensor_storage = tensor_storage or {}
        self.prefix_aliases = prefix_aliases or {}
        self._eager_checked = False
        self.rank_sliced_metadata: dict[str, Any] | None = None
        self._index_prefixes: dict[str, set[str]] | None = None
        self._index_aliases: dict[str, str] | None = None

    def get_name(self) -> QuantizationMethods:
        return "exl3"

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        # The kernel boundary is always fp16.  BF16 model activations are cast
        # in apply() and converted back after the fp16 bias addition.
        return [torch.float16, torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 80

    @staticmethod
    def get_config_filenames() -> list[str]:
        return ["quantization_config.json"]

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> Exl3Config:
        return cls(
            bits=config.get("bits"),
            head_bits=config.get("head_bits"),
            codebook=config.get("codebook"),
            version=config.get("version"),
            tensor_storage=config.get("tensor_storage"),
            prefix_aliases=config.get("prefix_aliases"),
        )

    @classmethod
    def override_quantization_method(
        cls,
        hf_quant_cfg: dict[str, Any],
        user_quant: str | None,
        hf_config: PretrainedConfig | None = None,
    ) -> QuantizationMethods | None:
        del hf_quant_cfg
        if user_quant is not None and user_quant != "exl3":
            return None
        metadata = getattr(hf_config, "hybrid_tr3_tail", None)
        if isinstance(metadata, dict) and metadata.get("format") == _RANK_SLICED_FORMAT:
            return "exl3"
        return None

    def maybe_update_config(
        self,
        model_name: str,
        hf_config: PretrainedConfig | None = None,
        revision: str | None = None,
    ) -> None:
        rank_sliced = getattr(hf_config, "hybrid_tr3_tail", None)
        if (
            isinstance(rank_sliced, dict)
            and rank_sliced.get("format") == _RANK_SLICED_FORMAT
        ):
            self._configure_rank_sliced(rank_sliced)

        # vLLM returns the summary embedded in config.json without consulting
        # get_config_filenames().  Hydrate the per-module records explicitly.
        # Rank-sliced checkpoints still need these records for dense linears;
        # only routed-expert storage is described by rank_sliced_metadata.
        if not self.tensor_storage:
            resolved_revision = revision
            if resolved_revision is None and hf_config is not None:
                resolved_revision = getattr(hf_config, "_commit_hash", None)
            config = get_hf_file_to_dict(
                "quantization_config.json",
                model_name,
                revision=resolved_revision,
            )
            if not config or not config.get("tensor_storage"):
                # Rank-sliced checkpoints may quantize only routed experts;
                # their complete EXL3 layout lives in rank_sliced_metadata and
                # non-routed tensors remain in their native checkpoint dtype.
                # Dense/expert hybrid checkpoints still provide tensor_storage
                # and continue through the validation below.
                if self.rank_sliced_metadata is not None:
                    return
                raise ValueError(
                    "EXL3 requires quantization_config.json with a non-empty "
                    "tensor_storage map. For branch-indexed Hugging Face repos, "
                    "download/serve an actual bpw revision rather than main."
                )
            self.bits = config.get("bits", self.bits)
            self.head_bits = config.get("head_bits", self.head_bits)
            self.codebook = config.get("codebook", self.codebook)
            self.version = config.get("version", self.version)
            self.tensor_storage = config["tensor_storage"]

        self._validate_storage_metadata()
        self._force_independent_lm_head(hf_config)

    def _configure_rank_sliced(self, metadata: dict[str, Any]) -> None:
        required = {
            "bits",
            "codebook",
            "experts_per_layer",
            "moe_layers",
            "tensor_schema",
            "tp",
        }
        missing = sorted(required.difference(metadata))
        if missing:
            raise ValueError(
                "rank-sliced EXL3 metadata is missing: " + ", ".join(missing)
            )
        if metadata["codebook"] != "mcg":
            raise ValueError(
                "rank-sliced EXL3 currently requires the MCG codebook, got "
                f"{metadata['codebook']!r}"
            )
        layers = metadata["moe_layers"]
        if (
            not isinstance(layers, list)
            or len(layers) != 2
            or int(layers[0]) < 0
            or int(layers[1]) < int(layers[0])
        ):
            raise ValueError("rank-sliced EXL3 moe_layers must be [first, last]")
        expected_schema = (
            "model.layers.{L}.mlp.experts.{E}.{proj}.rank{r}.{trellis|suh|svh|mcg}"
        )
        if metadata["tensor_schema"] != expected_schema:
            raise ValueError(
                "unsupported rank-sliced EXL3 tensor schema: "
                f"{metadata['tensor_schema']!r}"
            )
        self.rank_sliced_metadata = dict(metadata)
        self.bits = float(metadata["bits"])
        self.codebook = str(metadata["codebook"])
        self.version = str(metadata.get("exllamav3_version", "rank-sliced"))

    def apply_vllm_mapper(self, hf_to_vllm_mapper: WeightsMapper) -> None:
        # Keep both spellings: loader prefixes use vLLM names, while packed
        # source-matrix discovery intentionally refers to the unstacked HF name.
        mapped = hf_to_vllm_mapper.apply_dict(self.tensor_storage)
        self.tensor_storage = {**self.tensor_storage, **mapped}

    def _validate_storage_metadata(self) -> None:
        bad: list[str] = []
        exl3_count = 0
        for prefix, entry in self.tensor_storage.items():
            if entry.get("quant_format") != "exl3":
                continue
            exl3_count += 1
            stored = entry.get("stored_tensors", {})
            suffixes = {name.rsplit(".", 1)[-1] for name in stored}
            required = {"trellis"}
            if not ({"suh", "su"} & suffixes):
                required.add("suh|su")
            if not ({"svh", "sv"} & suffixes):
                required.add("svh|sv")
            missing = [name for name in required if name not in suffixes]
            if missing:
                bad.append(f"{prefix}: missing {','.join(sorted(missing))}")
            if {"mcg", "mul1"} <= suffixes:
                bad.append(f"{prefix}: both mcg and mul1 are present")
        if not exl3_count:
            raise ValueError("quantization_config.json has no EXL3 tensor records")
        if bad:
            raise ValueError("Invalid EXL3 tensor metadata: " + "; ".join(bad[:16]))

    def _force_independent_lm_head(self, hf_config: PretrainedConfig | None) -> None:
        if hf_config is None or not self.has_quantized_lm_head():
            return
        configs: list[Any] = [hf_config]
        try:
            text_config = hf_config.get_text_config()
        except (AttributeError, TypeError):
            text_config = None
        if text_config is not None and text_config is not hf_config:
            configs.append(text_config)
        changed = False
        for config in configs:
            if getattr(config, "tie_word_embeddings", False):
                config.tie_word_embeddings = False
                changed = True
        if changed:
            logger.warning_once(
                "EXL3 metadata contains an independently quantized lm_head; "
                "overriding tie_word_embeddings so vLLM instantiates it."
            )

    def _require_enforce_eager(self) -> None:
        if os.environ.get("VLLM_EXL3_ALLOW_GRAPHS") == "1":
            # Opt-in: the decode path pre-tunes the shapes it captures, so the
            # autotune that made eager mandatory has already run.
            return
        if self.rank_sliced_metadata is not None:
            # The routed-expert path is eagerly planned before graph capture.
            return
        # exllamav3_ext's exl3_gemm autotunes with timing launches on the first
        # call per (m-bucket, k, n, K) shape hash; under CUDA-graph capture
        # those launches fault, and m-bucketing means a warmup pass cannot
        # reliably cover every bucket. Fail fast at build time instead of
        # faulting mid-capture.
        if self._eager_checked:
            return
        self._eager_checked = True
        vllm_config = get_current_vllm_config_or_none()
        if vllm_config is None:
            return
        if not vllm_config.model_config.enforce_eager:
            raise ValueError(
                "The EXL3 quantization backend requires eager execution: "
                "pass --enforce-eager (enforce_eager=True). exl3_gemm "
                "autotunes with timing launches on first use per shape "
                "bucket, which is incompatible with CUDA-graph capture."
            )

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        self._require_enforce_eager()
        is_lm_head = layer.__class__.__name__ == "ParallelLMHead"
        if is_lm_head and not prefix:
            prefix = "lm_head"
        if isinstance(layer, LinearBase) or is_lm_head:
            if not self._linear_prefix_is_exl3(prefix):
                return UnquantizedLinearMethod()
            return Exl3LinearMethod(self)
        if isinstance(layer, RoutedExperts):
            if not self._moe_prefix_is_exl3(prefix, layer):
                return None
            return Exl3MoEMethod(self, layer.moe_config)
        if isinstance(layer, Attention):
            # EXL3 quantizes model weights, not the KV cache. Register the
            # generic KV-cache scale parameters so calibrated k/v scales can
            # still be loaded when the runtime cache dtype is FP8.
            return BaseKVCacheMethod(self)
        return None

    @staticmethod
    def _storage_candidates(prefix: str) -> list[str]:
        candidates = [prefix]
        if prefix.startswith("model."):
            candidates.append(prefix.removeprefix("model."))
        else:
            candidates.append(f"model.{prefix}")

        # Multimodal wrappers add or drop a leading model/language_model
        # segment relative to vLLM text-only module paths.
        parts = prefix.split(".")
        for removable in ("model", "language_model"):
            for idx in range(0, len(parts) - 1):
                if parts[idx] != removable:
                    continue
                collapsed = ".".join(parts[:idx] + parts[idx + 1 :])
                candidates.extend((collapsed, f"model.{collapsed}"))
                if collapsed.startswith("model."):
                    candidates.append(collapsed.removeprefix("model."))
        return list(dict.fromkeys(candidates))

    def _storage_entry(self, prefix: str) -> dict[str, Any] | None:
        alias = self.prefix_aliases.get(prefix)
        if alias:
            entry = self.tensor_storage.get(alias)
            if entry is not None:
                return entry
        candidates = self._storage_candidates(prefix)
        for candidate in candidates:
            entry = self.tensor_storage.get(candidate)
            if entry is not None:
                return entry
        return self._index_entry(candidates)

    def _checkpoint_index(self) -> dict[str, set[str]]:
        # Tensor field names per module prefix, from the shard index.
        # The converter manifest can omit modules that are quantized in the
        # shards (multimodal towers, adapters). The index says what the
        # checkpoint actually stores, so it decides whether a layer is EXL3.
        if self._index_prefixes is not None:
            return self._index_prefixes
        prefixes: dict[str, set[str]] = {}
        weight_map: dict[str, str] = {}
        try:
            vllm_config = get_current_vllm_config_or_none()
            model_path = (
                getattr(vllm_config.model_config, "model", None)
                if vllm_config is not None
                else None
            )
            if model_path:
                index_path = Path(model_path) / "model.safetensors.index.json"
                if index_path.is_file():
                    weight_map = json.loads(index_path.read_text()).get(
                        "weight_map", {}
                    )
        except Exception:
            weight_map = {}
        for name in weight_map:
            leaf = name.rsplit(".", 1)[-1]
            if leaf not in ("trellis", "suh", "svh", "su", "sv", "mcg", "mul1"):
                continue
            prefixes.setdefault(name.rsplit(".", 1)[0], set()).add(leaf)
        aliases: dict[str, str] = {}
        for prefix in prefixes:
            parent, _, leaf = prefix.rpartition(".")
            if parent and leaf.isdigit() and parent not in aliases:
                aliases[parent] = prefix
        self._index_aliases = aliases
        self._index_prefixes = prefixes
        return prefixes

    def _index_entry(self, candidates: list[str]) -> dict[str, Any] | None:
        index = self._checkpoint_index()
        if not index:
            return None
        # vLLM renames some modules on load (a Sequential adapter at
        # linear_proj.0 becomes linear_proj.linear_fc1, for example).
        # The shard index keeps the checkpoint name, so a numeric leaf
        # is aliased to its container and that path is tried too.
        aliases = self._index_aliases or {}
        # A renamed submodule is matched through its container: the
        # adapter at linear_proj.0 arrives as linear_proj.linear_fc1.
        extended = list(candidates)
        for candidate in candidates:
            parent = candidate.rsplit(".", 1)[0] if "." in candidate else None
            if parent and parent not in extended:
                extended.append(parent)
        for candidate in extended:
            leaves = index.get(candidate)
            if leaves is None:
                alias = aliases.get(candidate)
                leaves = index.get(alias) if alias else None
            if leaves:
                return {
                    "quant_format": "exl3",
                    "stored_tensors": {
                        f"{candidate}.{leaf}": {} for leaf in sorted(leaves)
                    },
                }
        return None
    def _is_exl3_prefix(self, prefix: str) -> bool:
        entry = self._storage_entry(prefix)
        if entry is None:
            return False
        if entry.get("quant_format") == "exl3":
            return True
        # A stored trellis is proof on its own: manifests written by
        # the converter can omit the format flag on added entries.
        return any(
            name.endswith(".trellis")
            for name in entry.get("stored_tensors", {})
        )

    def _linear_prefix_is_exl3(self, prefix: str) -> bool:
        if self._is_exl3_prefix(prefix):
            return True
        leaf = prefix.rsplit(".", 1)[-1]
        source_leaves = self.packed_modules_mapping.get(leaf)
        if not source_leaves:
            return False
        base = prefix.rsplit(".", 1)[0] if "." in prefix else ""
        return all(
            self._is_exl3_prefix(f"{base}.{source}" if base else source)
            for source in source_leaves
        )

    def _moe_prefix_is_exl3(
        self, prefix: str, layer: torch.nn.Module | None = None
    ) -> bool:
        if self.rank_sliced_metadata is not None:
            match = re.search(r"layers\.(\d+)\b", prefix)
            if match is None:
                return False
            first, last = (int(v) for v in self.rank_sliced_metadata["moe_layers"])
            return first <= int(match.group(1)) <= last
        # Use the layer's checkpoint projection names (the same fields
        # _validate_codebooks keys off) so remapped-projection MoE
        # checkpoints are still detected; fall back to the defaults when the
        # layer variant does not carry them.
        projections = tuple(
            getattr(layer, attr, default)
            for attr, default in (
                ("ckpt_gate_proj_name", "gate_proj"),
                ("ckpt_up_proj_name", "up_proj"),
                ("ckpt_down_proj_name", "down_proj"),
            )
        )
        expert_prefixes = (f"{prefix}.0", f"{prefix}.experts.0")
        return any(
            all(
                self._is_exl3_prefix(f"{expert}.{projection}")
                for projection in projections
            )
            for expert in expert_prefixes
        )

    def codebook_for_prefix(self, prefix: str) -> str | None:
        if self.rank_sliced_metadata is not None and ".mlp.experts." in prefix:
            match = re.search(r"layers\.(\d+)\b", prefix)
            if match is None:
                return None
            first, last = (int(v) for v in self.rank_sliced_metadata["moe_layers"])
            return "mcg" if first <= int(match.group(1)) <= last else None
        entry = self._storage_entry(prefix)
        if entry is None:
            return None
        suffixes = {name.rsplit(".", 1)[-1] for name in entry.get("stored_tensors", {})}
        if "mcg" in suffixes:
            return "mcg"
        if "mul1" in suffixes:
            return "mul1"
        return None

    def has_quantized_lm_head(self) -> bool:
        return self._is_exl3_prefix("lm_head")

    def normalize_rank_sliced_weight_name(self, name: str) -> str | None:
        """Drop non-local TP payloads and remove the serialized rank segment."""
        if self.rank_sliced_metadata is None:
            return name
        match = _RANK_SLICED_WEIGHT_RE.match(name)
        if match is None:
            return name
        if int(match.group("rank")) != get_tensor_model_parallel_rank():
            return None
        return f"{match.group('prefix')}.{match.group('field')}"


class Exl3Parameter(BasevLLMParameter):
    """Zero-sized parameter holding independently shaped EXL3 components."""

    def __new__(cls, *, weight_loader):
        data = torch.empty(0, dtype=torch.uint8)
        return super().__new__(cls, data=data, weight_loader=weight_loader)

    def __init__(self, *, weight_loader):
        self.exl3_tensors: dict[ShardId, torch.Tensor] = {}
        super().__init__(data=self.data, weight_loader=weight_loader)

    def load_exl3_weight(
        self,
        loaded_weight: torch.Tensor,
        shard_id: ShardId = None,
    ) -> None:
        # A rank-sliced checkpoint stores both TP ranks in each safetensors
        # shard. Dense EXL3 tensors are otherwise left as views into those
        # mappings, pinning every full source shard until post-load processing.
        # Copy only this small dense payload so the mapping can close.
        if getattr(self, "exl3_copy_on_load", False):
            loaded_weight = loaded_weight.clone(memory_format=torch.contiguous_format)
        self.exl3_tensors[shard_id] = loaded_weight.contiguous()


def _exl3_weight_loader(
    param: Exl3Parameter,
    loaded_weight: torch.Tensor,
    loaded_shard_id: ShardId = None,
) -> None:
    param.load_exl3_weight(loaded_weight, loaded_shard_id)


class Exl3LinearMethod(LinearMethodBase):
    def __init__(self, quant_config: Exl3Config) -> None:
        self.quant_config = quant_config

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        del params_dtype, extra_weight_attrs
        if layer.__class__.__name__ == "ParallelLMHead":
            org = getattr(layer, "org_vocab_size", None)
            total = getattr(layer, "num_embeddings", None)
            if org is not None and total is not None and org != total:
                raise NotImplementedError(
                    "EXL3 lm_head with added vocabulary is unsupported: the "
                    f"trellis tensor covers the original {org} rows but the "
                    f"layer allocates {total}; TP slicing would silently "
                    "misalign. Strip --lora-extra-vocab-size / added tokens "
                    "or leave lm_head unquantized."
                )
        # Respect the layer's effective topology. disable_tp linears set their
        # own tp_size=1, while ReplicatedLinear carries full weights even when
        # the process-wide tensor group is larger than one.
        if isinstance(layer, ReplicatedLinear):
            layer.exl3_tp_rank = 0
            layer.exl3_tp_size = 1
        else:
            layer.exl3_tp_rank = getattr(
                layer, "tp_rank", get_tensor_model_parallel_rank()
            )
            layer.exl3_tp_size = getattr(
                layer, "tp_size", get_tensor_model_parallel_world_size()
            )
        layer.exl3_input_size = input_size
        layer.exl3_input_size_per_partition = input_size_per_partition
        layer.exl3_output_size = output_size
        layer.exl3_output_partition_sizes = output_partition_sizes
        layer.exl3_shard_ids = self._shard_ids_for_layer(layer, output_partition_sizes)
        layer.exl3_parallel_mode = (
            "row" if input_size_per_partition != input_size else "column"
        )
        source_prefixes = self._source_prefixes_for_layer(layer, layer.exl3_shard_ids)
        layer.exl3_expected_codebooks = {
            shard_id: self.quant_config.codebook_for_prefix(source_prefix)
            for shard_id, source_prefix in zip(
                layer.exl3_shard_ids, source_prefixes, strict=True
            )
        }

        # su/sv are legacy packed sign bitfields.  Modern checkpoints load
        # suh/svh directly.
        for name in ("suh", "svh", "su", "sv", "trellis", "mcg", "mul1"):
            param = Exl3Parameter(weight_loader=_exl3_weight_loader)
            param.exl3_copy_on_load = self.quant_config.rank_sliced_metadata is not None
            layer.register_parameter(name, param)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        _exl3_trace("linear")
        self._materialize_legacy_hadamard(layer)
        missing: list[str] = []
        for attr in ("suh", "svh", "trellis"):
            param = getattr(layer, attr)
            for shard_id in layer.exl3_shard_ids:
                if shard_id not in param.exl3_tensors:
                    missing.append(f"{attr}[{shard_id!r}]")
        for shard_id in layer.exl3_shard_ids:
            expected = layer.exl3_expected_codebooks[shard_id]
            has_mcg = shard_id in layer.mcg.exl3_tensors
            has_mul1 = shard_id in layer.mul1.exl3_tensors
            if has_mcg and has_mul1:
                missing.append(f"codebook[{shard_id!r}]=both mcg and mul1")
            elif expected == "mcg" and not has_mcg:
                missing.append(f"mcg[{shard_id!r}]")
            elif expected == "mul1" and not has_mul1:
                missing.append(f"mul1[{shard_id!r}]")
            elif expected is None and (has_mcg or has_mul1):
                missing.append(f"unexpected codebook[{shard_id!r}]")
        if missing:
            prefix = getattr(layer, "prefix", layer.__class__.__name__)
            raise ValueError(
                f"Missing or inconsistent EXL3 tensors for {prefix}: "
                + ", ".join(missing)
            )

        self._validate_loaded_tensors(layer)
        self._shard_tensors_for_tensor_parallel(layer)
        self._validate_loaded_tensors(layer)

        # device_loading_context has moved the zero-sized registered parameter
        # to the model target device.  Its device is the safest destination for
        # the tensors kept in the side dictionaries.
        device = layer.trellis.device
        for attr in ("suh", "svh", "trellis", "mcg", "mul1"):
            param = getattr(layer, attr)
            for shard_id, tensor in list(param.exl3_tensors.items()):
                param.exl3_tensors[shard_id] = tensor.to(
                    device=device, non_blocking=True
                ).contiguous()

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        original_shape = x.shape[:-1]
        original_dtype = x.dtype
        x_2d = x.reshape(-1, x.shape[-1]).to(torch.float16).contiguous()
        outputs = [
            self._apply_one(layer, x_2d, shard_id) for shard_id in layer.exl3_shard_ids
        ]
        output = outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=-1)
        if bias is not None:
            output = output + bias.to(dtype=output.dtype)
        output = output.reshape(*original_shape, output.shape[-1])
        return output if output.dtype == original_dtype else output.to(original_dtype)

    @staticmethod
    def _unpack_signs(bitfield: torch.Tensor) -> torch.Tensor:
        words = bitfield.contiguous().view(torch.uint16).to(torch.int32)
        masks = 1 << torch.arange(16, device=words.device, dtype=torch.int32)
        negative = (words.unsqueeze(-1) & masks) != 0
        return (
            torch.where(
                negative,
                torch.tensor(-1.0, device=words.device, dtype=torch.float16),
                torch.tensor(1.0, device=words.device, dtype=torch.float16),
            )
            .flatten()
            .contiguous()
        )

    @classmethod
    def _materialize_legacy_hadamard(cls, layer: torch.nn.Module) -> None:
        for packed_name, half_name in (("su", "suh"), ("sv", "svh")):
            packed = getattr(layer, packed_name).exl3_tensors
            half = getattr(layer, half_name).exl3_tensors
            for shard_id in layer.exl3_shard_ids:
                if shard_id not in half and shard_id in packed:
                    half[shard_id] = cls._unpack_signs(packed[shard_id])

    @staticmethod
    def _validate_marker(tensor: torch.Tensor, expected: int, name: str) -> None:
        if tensor.dtype != torch.int32 or tensor.numel() != 1:
            raise ValueError(f"EXL3 {name} must be a scalar int32 sentinel")
        value = int(tensor.reshape(()).item()) & 0xFFFFFFFF
        if value != expected:
            raise ValueError(
                f"Invalid EXL3 {name} sentinel 0x{value:08x}; expected 0x{expected:08x}"
            )

    @classmethod
    def _validate_loaded_tensors(cls, layer: torch.nn.Module) -> None:
        for shard_id in layer.exl3_shard_ids:
            trellis = layer.trellis.exl3_tensors[shard_id]
            suh = layer.suh.exl3_tensors[shard_id]
            svh = layer.svh.exl3_tensors[shard_id]
            if trellis.dtype != torch.int16 or trellis.ndim != 3:
                raise ValueError("EXL3 trellis must be rank-3 int16")
            if trellis.shape[2] % 16 or not 1 <= trellis.shape[2] // 16 <= 8:
                raise ValueError(
                    f"Invalid EXL3 trellis bit width {trellis.shape[2]} / 16"
                )
            if suh.dtype != torch.float16 or suh.ndim != 1:
                raise ValueError("EXL3 suh must be rank-1 float16")
            if svh.dtype != torch.float16 or svh.ndim != 1:
                raise ValueError("EXL3 svh must be rank-1 float16")
            k = trellis.shape[0] * 16
            n = trellis.shape[1] * 16
            if suh.numel() != k or svh.numel() != n:
                raise ValueError(
                    "EXL3 dimensions disagree: "
                    f"trellis={tuple(trellis.shape)}, suh={suh.numel()}, "
                    f"svh={svh.numel()}"
                )
            if k % _HADAMARD_BLOCK or n % _HADAMARD_BLOCK:
                raise ValueError(
                    f"EXL3 kernel dimensions must be {_HADAMARD_BLOCK}-aligned, "
                    f"got K={k}, N={n}"
                )
            if shard_id in layer.mcg.exl3_tensors:
                cls._validate_marker(
                    layer.mcg.exl3_tensors[shard_id], _MCG_SENTINEL, "mcg"
                )
            if shard_id in layer.mul1.exl3_tensors:
                cls._validate_marker(
                    layer.mul1.exl3_tensors[shard_id], _MUL1_SENTINEL, "mul1"
                )

    @staticmethod
    def _slice_exl3_tensor(
        tensor: torch.Tensor,
        *,
        dim: int,
        start: int,
        size: int,
    ) -> torch.Tensor:
        if start % _HADAMARD_BLOCK or size % _HADAMARD_BLOCK:
            axis = "output" if dim == 1 else "input"
            raise ValueError(
                f"EXL3 TP {axis} slice must be {_HADAMARD_BLOCK}-aligned, "
                f"got start={start}, size={size}"
            )
        return tensor.narrow(dim, start // 16, size // 16).contiguous()

    @staticmethod
    def _output_shard_size(layer: torch.nn.Module, shard_id: ShardId) -> int:
        if shard_id is None:
            return layer.exl3_output_partition_sizes[0]
        if isinstance(shard_id, str) and shard_id in ("q", "k", "v"):
            return layer.exl3_output_partition_sizes[{"q": 0, "k": 1, "v": 2}[shard_id]]
        if isinstance(shard_id, tuple):
            return sum(layer.exl3_output_partition_sizes[idx] for idx in shard_id)
        if isinstance(shard_id, int):
            return layer.exl3_output_partition_sizes[shard_id]
        return layer.exl3_output_partition_sizes[layer.exl3_shard_ids.index(shard_id)]

    @staticmethod
    def _qkv_output_start(
        layer: torch.nn.Module, shard_id: ShardId, shard_size: int
    ) -> int:
        if shard_id in ("k", "v"):
            shard_rank = layer.exl3_tp_rank // layer.num_kv_head_replicas
        else:
            shard_rank = layer.exl3_tp_rank
        return shard_rank * shard_size

    @classmethod
    def _shard_tensors_for_tensor_parallel(cls, layer: torch.nn.Module) -> None:
        if layer.exl3_tp_size == 1:
            return
        if layer.exl3_parallel_mode == "row":
            start = layer.exl3_tp_rank * layer.exl3_input_size_per_partition
            size = layer.exl3_input_size_per_partition
            for shard_id in layer.exl3_shard_ids:
                layer.suh.exl3_tensors[shard_id] = (
                    layer.suh.exl3_tensors[shard_id].narrow(0, start, size).contiguous()
                )
                layer.trellis.exl3_tensors[shard_id] = cls._slice_exl3_tensor(
                    layer.trellis.exl3_tensors[shard_id],
                    dim=0,
                    start=start,
                    size=size,
                )
            return

        already_sharded = cls._expand_tuple_output_shards(layer)
        for shard_id in layer.exl3_shard_ids:
            if shard_id in already_sharded:
                continue
            if cls._is_padded_qkv_value_shard(layer, shard_id):
                # EXL3 applies its output transform in 256-row blocks.  An
                # asymmetric V projection padded to the Q/K head width may not
                # have a block-aligned TP partition (for example 768 / TP2).
                # Keep the small V projection replicated, remove per-head
                # padding after GEMM, then select the rank-local heads.
                continue
            size = cls._output_shard_size(layer, shard_id)
            start = cls._qkv_output_start(layer, shard_id, size)
            layer.svh.exl3_tensors[shard_id] = (
                layer.svh.exl3_tensors[shard_id].narrow(0, start, size).contiguous()
            )
            layer.trellis.exl3_tensors[shard_id] = cls._slice_exl3_tensor(
                layer.trellis.exl3_tensors[shard_id],
                dim=1,
                start=start,
                size=size,
            )

    @staticmethod
    def _is_padded_qkv_value_shard(
        layer: torch.nn.Module, shard_id: ShardId
    ) -> bool:
        if not isinstance(layer, QKVParallelLinear) or shard_id != "v":
            return False
        if layer.v_head_size >= layer.head_size:
            return False
        source_n = layer.svh.exl3_tensors[shard_id].numel()
        logical_n = layer.total_num_kv_heads * layer.v_head_size
        padded_n = layer.total_num_kv_heads * layer.head_size
        if source_n == logical_n:
            return False
        if source_n != padded_n:
            raise ValueError(
                "EXL3 asymmetric QKV V projection has an unsupported output "
                f"width: source={source_n}, logical={logical_n}, "
                f"head-padded={padded_n}"
            )
        return True

    @classmethod
    def _trim_and_shard_padded_qkv_value(
        cls, layer: torch.nn.Module, output: torch.Tensor
    ) -> torch.Tensor:
        output = output.view(
            *output.shape[:-1], layer.total_num_kv_heads, layer.head_size
        )
        output = output[..., : layer.v_head_size]
        shard_rank = layer.exl3_tp_rank // layer.num_kv_head_replicas
        output = output.narrow(-2, shard_rank * layer.num_kv_heads, layer.num_kv_heads)
        return output.flatten(-2)

    @classmethod
    def _expand_tuple_output_shards(cls, layer: torch.nn.Module) -> set[int]:
        tuples = [sid for sid in layer.exl3_shard_ids if isinstance(sid, tuple)]
        if not tuples:
            return set()

        expanded_ids: list[ShardId] = []
        component_ids: set[int] = set()
        for shard_id in layer.exl3_shard_ids:
            if isinstance(shard_id, tuple):
                expanded_ids.extend(shard_id)
                component_ids.update(shard_id)
            else:
                expanded_ids.append(shard_id)

        for tuple_id in tuples:
            full_offsets: dict[int, int] = {}
            offset = 0
            for idx in tuple_id:
                full_offsets[idx] = offset
                offset += layer.exl3_output_partition_sizes[idx] * layer.exl3_tp_size
            for idx in tuple_id:
                size = layer.exl3_output_partition_sizes[idx]
                start = full_offsets[idx] + layer.exl3_tp_rank * size
                layer.suh.exl3_tensors[idx] = layer.suh.exl3_tensors[tuple_id]
                layer.svh.exl3_tensors[idx] = (
                    layer.svh.exl3_tensors[tuple_id].narrow(0, start, size).contiguous()
                )
                layer.trellis.exl3_tensors[idx] = cls._slice_exl3_tensor(
                    layer.trellis.exl3_tensors[tuple_id],
                    dim=1,
                    start=start,
                    size=size,
                )
                layer.exl3_expected_codebooks[idx] = layer.exl3_expected_codebooks[
                    tuple_id
                ]
                for marker in ("mcg", "mul1"):
                    tensors = getattr(layer, marker).exl3_tensors
                    if tuple_id in tensors:
                        tensors[idx] = tensors[tuple_id]
            for attr in ("suh", "svh", "trellis", "mcg", "mul1"):
                getattr(layer, attr).exl3_tensors.pop(tuple_id, None)
            layer.exl3_expected_codebooks.pop(tuple_id, None)

        layer.exl3_shard_ids = expanded_ids
        return component_ids

    @staticmethod
    def _shard_ids_for_layer(
        layer: torch.nn.Module,
        output_partition_sizes: list[int],
    ) -> list[ShardId]:
        if len(output_partition_sizes) == 1:
            return [None]
        prefix = getattr(layer, "prefix", "")
        if isinstance(layer, QKVParallelLinear) and len(output_partition_sizes) == 3:
            return ["q", "k", "v"]
        if prefix.endswith("in_proj_qkvz"):
            return [(0, 1, 2), 3]
        return list(range(len(output_partition_sizes)))

    def _source_prefixes_for_layer(
        self, layer: torch.nn.Module, shard_ids: list[ShardId]
    ) -> list[str]:
        prefix = getattr(layer, "prefix", "")
        if len(shard_ids) == 1:
            return [prefix or "lm_head"]
        leaf = prefix.rsplit(".", 1)[-1]
        base = prefix.rsplit(".", 1)[0] if "." in prefix else ""
        sources = self.quant_config.packed_modules_mapping.get(leaf)
        if sources and len(sources) == len(shard_ids):
            return [f"{base}.{source}" if base else source for source in sources]
        raise ValueError(
            f"EXL3 does not know the source matrices for packed layer {prefix}; "
            "add it to the model's packed_modules_mapping."
        )

    @staticmethod
    def _apply_one(
        layer: torch.nn.Module, x: torch.Tensor, shard_id: ShardId
    ) -> torch.Tensor:
        trellis = layer.trellis.exl3_tensors[shard_id]
        packed_k = trellis.shape[0] * 16
        if x.shape[-1] > packed_k:
            raise ValueError(
                f"EXL3 input width {x.shape[-1]} exceeds packed K={packed_k}"
            )
        if x.shape[-1] < packed_k:
            x = torch.nn.functional.pad(x, (0, packed_k - x.shape[-1]))
        output = _exl3_gemm(
            x,
            trellis,
            layer.suh.exl3_tensors[shard_id],
            layer.svh.exl3_tensors[shard_id],
            shard_id in layer.mcg.exl3_tensors,
            shard_id in layer.mul1.exl3_tensors,
        )
        if Exl3LinearMethod._is_padded_qkv_value_shard(layer, shard_id):
            return Exl3LinearMethod._trim_and_shard_padded_qkv_value(layer, output)
        logical_n = Exl3LinearMethod._output_shard_size(layer, shard_id)
        if output.shape[-1] < logical_n:
            raise ValueError(
                f"EXL3 packed N={output.shape[-1]} is below logical N={logical_n}"
            )
        return output[..., :logical_n]


class Exl3MoEParameter(BasevLLMParameter):
    """EXL3 tensors keyed by expert/projection, optionally in one GPU slab."""

    def __new__(
        cls,
        *,
        weight_loader,
        num_experts: int = 0,
        shard_ids: tuple[str, ...] = (),
        preallocate: bool = False,
    ):
        del num_experts, shard_ids, preallocate
        data = torch.empty(0, dtype=torch.uint8)
        return super().__new__(cls, data=data, weight_loader=weight_loader)

    def __init__(
        self,
        *,
        weight_loader,
        num_experts: int = 0,
        shard_ids: tuple[str, ...] = (),
        preallocate: bool = False,
    ):
        self.exl3_tensors: dict[tuple[int, str], torch.Tensor] = {}
        self.exl3_backing: torch.Tensor | None = None
        self.exl3_num_experts = int(num_experts)
        self.exl3_shard_ids = tuple(shard_ids)
        self.exl3_preallocate = bool(preallocate)
        super().__init__(data=self.data, weight_loader=weight_loader)

    def load_exl3_weight(
        self,
        loaded_weight: torch.Tensor,
        *,
        expert_id: int,
        shard_id: str,
    ) -> None:
        key = (int(expert_id), str(shard_id))
        if not self.exl3_preallocate:
            # Safetensors yields shard-backed tensor views.  Rank-sliced MoE
            # payloads are copied into preallocated slabs below, but scalar
            # MCG markers intentionally use this non-slab path.  Retaining a
            # contiguous scalar view would retain its entire source shard.
            self.exl3_tensors[key] = (
                loaded_weight.clone()
                if loaded_weight.numel() == 1
                else loaded_weight.contiguous()
            )
            return
        if self.exl3_num_experts <= 0 or shard_id not in self.exl3_shard_ids:
            raise ValueError(
                f"invalid EXL3 slab key expert={expert_id}, shard={shard_id!r}"
            )
        if not 0 <= int(expert_id) < self.exl3_num_experts:
            raise ValueError(
                f"EXL3 expert {expert_id} is outside [0, {self.exl3_num_experts})"
            )
        if self.device.type == "meta":
            raise RuntimeError("rank-sliced EXL3 slabs cannot be allocated on meta")
        if self.exl3_backing is None:
            prefix = (
                (len(self.exl3_shard_ids), self.exl3_num_experts)
                if len(self.exl3_shard_ids) > 1
                else (self.exl3_num_experts,)
            )
            self.exl3_backing = torch.empty(
                prefix + tuple(loaded_weight.shape),
                dtype=loaded_weight.dtype,
                device=self.device,
            )
        shard_index = self.exl3_shard_ids.index(shard_id)
        target = (
            self.exl3_backing[shard_index, expert_id]
            if len(self.exl3_shard_ids) > 1
            else self.exl3_backing[expert_id]
        )
        if tuple(target.shape) != tuple(loaded_weight.shape):
            raise ValueError(
                "rank-sliced EXL3 tensor shape changed within one slab: "
                f"expected={tuple(target.shape)}, got={tuple(loaded_weight.shape)}"
            )
        target.copy_(loaded_weight, non_blocking=True)
        self.exl3_tensors[key] = target


def _exl3_moe_weight_loader(
    param: Exl3MoEParameter,
    loaded_weight: torch.Tensor,
    weight_name: str,
    shard_id: str,
    expert_id: int,
    return_success: bool = False,
) -> bool | None:
    del weight_name
    param.load_exl3_weight(
        loaded_weight,
        expert_id=expert_id,
        shard_id=shard_id,
    )
    return True if return_success else None


# Model loaders (e.g. llama4-style paths) check this attribute before routing
# expert tensors through a param's weight_loader with MoE kwargs.
_exl3_moe_weight_loader.supports_moe_loading = True  # type: ignore[attr-defined]


# Rows per expert at which the grouped reconstruct tier pays for itself.
# Reconstruct expands an expert's packed trellis into an fp16 slab, so it moves
# roughly six times the weight bytes the direct trellis GEMM reads. That is a
# loss until a group has enough rows to be compute-bound rather than
# bandwidth-bound; below this the per-expert path is cheaper.
_RECON_MIN_ROWS = 256


class Exl3MoEMethod(FusedMoEMethodBase):
    """Correctness MoE path: route, then use three dense EXL3 GEMMs/expert."""

    def __init__(self, quant_config: Exl3Config, moe) -> None:
        super().__init__(moe)
        self.quant_config = quant_config

    def create_weights(
        self,
        layer: RoutedExperts,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        del params_dtype, extra_weight_attrs
        if self.moe.moe_parallel_config.use_ep:
            raise NotImplementedError(
                "EXL3 correctness MoE currently supports TP but not expert parallelism"
            )
        if self.moe.has_bias:
            raise NotImplementedError(
                "EXL3 correctness MoE does not yet support expert biases"
            )
        layer.exl3_tp_rank = self.moe.moe_parallel_config.tp_rank
        layer.exl3_tp_size = self.moe.moe_parallel_config.tp_size
        layer.exl3_hidden_size = hidden_size
        layer.exl3_intermediate_size_per_partition = intermediate_size_per_partition
        rank_sliced_metadata = self.quant_config.rank_sliced_metadata
        rank_sliced = rank_sliced_metadata is not None
        if rank_sliced_metadata is not None:
            checkpoint_tp = int(rank_sliced_metadata["tp"])
            if checkpoint_tp != layer.exl3_tp_size:
                raise ValueError(
                    "rank-sliced EXL3 checkpoint TP does not match runtime: "
                    f"checkpoint={checkpoint_tp}, runtime={layer.exl3_tp_size}"
                )
            expected_experts = int(rank_sliced_metadata["experts_per_layer"])
            if expected_experts != num_experts:
                raise ValueError(
                    "rank-sliced EXL3 expert count does not match the model: "
                    f"checkpoint={expected_experts}, model={num_experts}"
                )
            vllm_config = get_current_vllm_config_or_none()
            scheduler_config = (
                vllm_config.scheduler_config if vllm_config is not None else None
            )
            # No silent fallback: a wrong capacity here puts the target and the
            # rank-sliced MTP draft on different plans with no error, which is
            # exactly the class of mismatch that corrupts only at scale.
            if (
                scheduler_config is None
                or getattr(scheduler_config, "max_num_batched_tokens", None) is None
            ):
                raise ValueError(
                    "EXL3 rank-sliced MoE requires scheduler_config."
                    "max_num_batched_tokens to plan its Trellis arena; refusing to "
                    "guess a capacity."
                )
            layer.exl3_max_num_batched_tokens = int(
                scheduler_config.max_num_batched_tokens
            )
            assert vllm_config is not None
            # Stamp the layer role while the model-construction config context
            # is still active. Forward time (the profile pass and CUDA graph
            # capture) runs with no current vllm config, so neither name- nor
            # index-based detection can resolve the role there -- a GLM-5.2
            # style MTP head is named exactly like a target layer
            # (model.layers.<num_hidden_layers>.*). runner_type is minted as
            # "draft" for every model-backed speculator draft
            # (SpeculativeConfig.__post_init__ -> ModelConfig(runner="draft")),
            # which also covers speculators that bypass load_eagle_model.
            layer.exl3_is_draft = (
                getattr(vllm_config.model_config, "runner_type", None) == "draft"
            )
        for prefix, shard_ids in (("w13", ("w1", "w3")), ("w2", ("w2",))):
            for suffix in ("suh", "svh", "trellis", "mcg", "mul1"):
                layer.register_parameter(
                    f"{prefix}_{suffix}",
                    Exl3MoEParameter(
                        weight_loader=_exl3_moe_weight_loader,
                        num_experts=num_experts,
                        shard_ids=shard_ids,
                        preallocate=rank_sliced and suffix in {"suh", "svh", "trellis"},
                    ),
                )

    def process_weights_after_loading(self, layer: RoutedExperts) -> None:
        _exl3_trace("moe")
        required = {"w13": ("w1", "w3"), "w2": ("w2",)}
        missing: list[str] = []
        for prefix, shard_ids in required.items():
            for attr in ("suh", "svh", "trellis"):
                tensors = getattr(layer, f"{prefix}_{attr}").exl3_tensors
                for expert_id in range(layer.local_num_experts):
                    for shard_id in shard_ids:
                        if (expert_id, shard_id) not in tensors:
                            missing.append(f"{prefix}_{attr}[{expert_id},{shard_id}]")
        if missing:
            raise ValueError(
                f"Missing EXL3 MoE tensors for {layer.layer_name}: "
                + ", ".join(missing[:32])
                + (" ..." if len(missing) > 32 else "")
            )
        self._validate_codebooks(layer)
        if self.quant_config.rank_sliced_metadata is None:
            self._shard_tensors_for_tensor_parallel(layer)
        device = layer.w13_trellis.device
        # Expert tensors of one projection share a shape, so a single stacked
        # transfer replaces one .to()/.contiguous() per expert. On a full model
        # the per-tensor form issues roughly a million tiny copies and stalls
        # startup for many minutes.
        for prefix in ("w13", "w2"):
            for attr in ("suh", "svh", "trellis", "mcg", "mul1"):
                param = getattr(layer, f"{prefix}_{attr}")
                items = list(param.exl3_tensors.items())
                if not items:
                    continue
                shapes = {tensor.shape for _, tensor in items}
                if len(shapes) == 1 and items[0][1].dim() > 0:
                    stacked = torch.stack([tensor for _, tensor in items]).to(
                        device=device, non_blocking=True
                    )
                    for index, (key, _) in enumerate(items):
                        param.exl3_tensors[key] = stacked[index]
                    param._exl3_stacked = stacked
                else:
                    for key, tensor in items:
                        param.exl3_tensors[key] = tensor.to(
                            device=device, non_blocking=True
                        ).contiguous()
        self._validate_moe_shapes(layer)
        # Every layer owns its tables; building them lazily would allocate and
        # copy inside CUDA graph capture on the first replay.
        for group, shard_id in (("w13", "w1"), ("w13", "w3"), ("w2", "w2")):
            self._expert_ptr_table(layer, group, shard_id)
        self._build_batch_recon(layer)
        self._pretune_decode_shapes(layer)

    def _build_batch_recon(self, layer: RoutedExperts) -> None:
        """Per-layer constants for the grouped prefill tier.

        The tier itself lives in exllamav3 (moe_batch_recon): it dequantises a
        group of experts once, runs one batched GEMM per projection over the
        group slab, and scatters in fixed expert order. Building it here means
        prefill costs groups rather than experts in kernel launches.
        """
        layer._exl3_batch_recon = None
        if self.quant_config.rank_sliced_metadata is not None:
            return
        try:
            from exllamav3.modules.moe_batch_recon import BatchReconLayer
        except Exception as exc:  # pragma: no cover - install-dependent
            logger.warning_once("EXL3 grouped prefill tier unavailable: %s", exc)
            return

        count = int(layer.local_num_experts)
        inter = int(layer.exl3_intermediate_size_per_partition)
        hidden = int(layer.exl3_hidden_size)
        # exllamav3 dims are (k, n, K) where K is the bitrate the trellis was
        # packed at, not a row count: a trellis is [k/16, n/16, 16*K].
        t13 = layer.w13_trellis.exl3_tensors[(0, "w1")]
        t2 = layer.w2_trellis.exl3_tensors[(0, "w2")]
        bitrate13 = int(t13.shape[2]) // 16
        bitrate2 = int(t2.shape[2]) // 16
        dims_g = (hidden, inter, bitrate13)
        dims_u = (hidden, inter, bitrate13)
        dims_d = (inter, hidden, bitrate2)
        cb_g = self._codebook_flags(layer, "w13", "w1")
        cb_u = self._codebook_flags(layer, "w13", "w3")
        cb_d = self._codebook_flags(layer, "w2", "w2")
        scales = {
            "g": self._expert_scales(layer, "w13", "w1"),
            "u": self._expert_scales(layer, "w13", "w3"),
            "d": self._expert_scales(layer, "w2", "w2"),
        }
        activation = "silu"
        limit = 0.0
        if layer.activation == MoEActivation.SWIGLUSTEP:
            limit = float(getattr(layer, "swiglu_limit", 0.0) or 0.0)
        try:
            recon = BatchReconLayer(
                dims_g,
                dims_u,
                dims_d,
                cb_g,
                cb_u,
                cb_d,
                activation,
                limit,
                layer.w13_trellis.device,
                scales,
            )
            recon.set_static_pointers(
                self._expert_ptr_table(layer, "w13", "w1")[0],
                self._expert_ptr_table(layer, "w13", "w3")[0],
                self._expert_ptr_table(layer, "w2", "w2")[0],
            )
        except Exception as exc:  # pragma: no cover - config-dependent
            logger.warning_once("EXL3 grouped prefill tier disabled: %s", exc)
            return
        layer._exl3_batch_recon = recon
        logger.info_once(
            "EXL3 grouped prefill tier ready: cap=%d max_rows=%d",
            recon.cap,
            recon.max_rows,
        )

    @staticmethod
    def _codebook_flags(layer: RoutedExperts, group: str, shard_id: str):
        mcg = getattr(layer, f"{group}_mcg").exl3_tensors
        mul1 = getattr(layer, f"{group}_mul1").exl3_tensors
        has_mcg = (0, shard_id) in mcg
        has_mul1 = (0, shard_id) in mul1
        return (has_mcg, has_mul1)

    @staticmethod
    def _expert_scales(layer: RoutedExperts, group: str, shard_id: str):
        suh = getattr(layer, f"{group}_suh").exl3_tensors
        svh = getattr(layer, f"{group}_svh").exl3_tensors
        return (
            [suh[(e, shard_id)] for e in range(int(layer.local_num_experts))],
            [svh[(e, shard_id)] for e in range(int(layer.local_num_experts))],
        )

        if self.quant_config.rank_sliced_metadata is not None:
            # Rank-sliced payloads keep their per-expert tensors, so the same
            # per-expert path below serves them.
            return


    def _pretune_decode_shapes(self, layer: RoutedExperts) -> None:
        """Prime the ext's autotune for the shapes decode will capture.

        exl3_mgemm tunes with timing launches on first use; a graph replay
        cannot run those. One dummy call per distinct shape on the first MoE
        layer is enough because the shapes are identical across layers.
        """
        if os.environ.get("VLLM_EXL3_ALLOW_GRAPHS") != "1":
            return
        if getattr(self.quant_config, "_exl3_pretuned", False):
            return
        self.quant_config._exl3_pretuned = True
        try:
            ext = _load_exl3_ext()
            device = layer.w13_trellis.device
            bits = int(self.quant_config.bits)
            # The capturable path runs one mgemm per token with exactly top-k
            # slots, so the layer routing width is the only shape to prime.
            topk = int(getattr(layer, "top_k", 8))
            slot_counts = (topk,)
            ptrs = lambda ptr, count: torch.tensor(
                [ptr] * count, dtype=torch.int64, device=device
            )
            for group, shard_id, k, n in (
                ("w13", "w1", int(layer.exl3_hidden_size), int(layer.exl3_intermediate_size_per_partition)),
                ("w2", "w2", int(layer.exl3_intermediate_size_per_partition), int(layer.exl3_hidden_size)),
            ):
                trellis = getattr(layer, f"{group}_trellis")
                suh = getattr(layer, f"{group}_suh")
                svh = getattr(layer, f"{group}_svh")
                mcg = getattr(layer, f"{group}_mcg")
                mul1 = getattr(layer, f"{group}_mul1")
                t0 = trellis.exl3_tensors[(0, shard_id)]
                suh0 = suh.exl3_tensors[(0, shard_id)]
                svh0 = svh.exl3_tensors[(0, shard_id)]
                has_mcg = (0, shard_id) in mcg.exl3_tensors
                has_mul1 = (0, shard_id) in mul1.exl3_tensors
                for slots in slot_counts:
                    x = torch.zeros(
                        (1, slots, k), dtype=torch.float16, device=device
                    )
                    out = torch.empty(
                        (slots, slots, n), dtype=torch.float16, device=device
                    )
                    x_had = torch.empty(
                        (slots, slots, k), dtype=torch.float16, device=device
                    )
                    ext.exl3_mgemm(
                        x,
                        ptrs(t0.data_ptr(), slots),
                        out,
                        ptrs(suh0.data_ptr(), slots),
                        x_had,
                        ptrs(svh0.data_ptr(), slots),
                        None,
                        None,
                        bits,
                        -1,
                        has_mcg,
                        has_mul1,
                        -1,
                        -1,
                        0,
                        1,
                        None,
                        None,
                    )
            logger.info_once("EXL3 decode shapes pre-tuned for CUDA graph capture")
        except Exception as exc:  # pragma: no cover - diagnostic only
            logger.warning("EXL3 decode pre-tune skipped: %s", exc)

    def _validate_codebooks(self, layer: RoutedExperts) -> None:
        projections = {
            "w1": layer.ckpt_gate_proj_name,
            "w2": layer.ckpt_down_proj_name,
            "w3": layer.ckpt_up_proj_name,
        }
        for expert_id in range(layer.local_num_experts):
            for shard_id, projection in projections.items():
                prefix = f"{layer.layer_name}.{expert_id}.{projection}"
                expected = self.quant_config.codebook_for_prefix(prefix)
                group = "w2" if shard_id == "w2" else "w13"
                key = (expert_id, shard_id)
                has_mcg = key in getattr(layer, f"{group}_mcg").exl3_tensors
                has_mul1 = key in getattr(layer, f"{group}_mul1").exl3_tensors
                if has_mcg and has_mul1:
                    raise ValueError(f"EXL3 MoE {prefix} has both codebooks")
                if expected == "mcg" and not has_mcg:
                    raise ValueError(f"EXL3 MoE {prefix} is missing mcg")
                if expected == "mul1" and not has_mul1:
                    raise ValueError(f"EXL3 MoE {prefix} is missing mul1")
                if expected is None and (has_mcg or has_mul1):
                    raise ValueError(
                        f"EXL3 MoE {prefix} has an unexpected codebook marker"
                    )
                if has_mcg:
                    Exl3LinearMethod._validate_marker(
                        getattr(layer, f"{group}_mcg").exl3_tensors[key],
                        _MCG_SENTINEL,
                        "mcg",
                    )
                if has_mul1:
                    Exl3LinearMethod._validate_marker(
                        getattr(layer, f"{group}_mul1").exl3_tensors[key],
                        _MUL1_SENTINEL,
                        "mul1",
                    )

    @classmethod
    def _shard_tensors_for_tensor_parallel(cls, layer: RoutedExperts) -> None:
        if layer.exl3_tp_size == 1:
            return
        start = layer.exl3_tp_rank * layer.exl3_intermediate_size_per_partition
        size = layer.exl3_intermediate_size_per_partition
        for expert_id in range(layer.local_num_experts):
            for shard_id in ("w1", "w3"):
                key = (expert_id, shard_id)
                layer.w13_svh.exl3_tensors[key] = (
                    layer.w13_svh.exl3_tensors[key].narrow(0, start, size).contiguous()
                )
                layer.w13_trellis.exl3_tensors[key] = (
                    Exl3LinearMethod._slice_exl3_tensor(
                        layer.w13_trellis.exl3_tensors[key],
                        dim=1,
                        start=start,
                        size=size,
                    )
                )
            key = (expert_id, "w2")
            layer.w2_suh.exl3_tensors[key] = (
                layer.w2_suh.exl3_tensors[key].narrow(0, start, size).contiguous()
            )
            layer.w2_trellis.exl3_tensors[key] = Exl3LinearMethod._slice_exl3_tensor(
                layer.w2_trellis.exl3_tensors[key],
                dim=0,
                start=start,
                size=size,
            )

    @staticmethod
    def _validate_moe_shapes(layer: RoutedExperts) -> None:
        for expert_id in range(layer.local_num_experts):
            for group, shard_ids in (("w13", ("w1", "w3")), ("w2", ("w2",))):
                for shard_id in shard_ids:
                    key = (expert_id, shard_id)
                    trellis = getattr(layer, f"{group}_trellis").exl3_tensors[key]
                    suh = getattr(layer, f"{group}_suh").exl3_tensors[key]
                    svh = getattr(layer, f"{group}_svh").exl3_tensors[key]
                    if (
                        trellis.dtype != torch.int16
                        or trellis.ndim != 3
                        or trellis.shape[2] % 16
                        or not 1 <= trellis.shape[2] // 16 <= 8
                        or suh.dtype != torch.float16
                        or suh.ndim != 1
                        or svh.dtype != torch.float16
                        or svh.ndim != 1
                        or suh.numel() != trellis.shape[0] * 16
                        or svh.numel() != trellis.shape[1] * 16
                        or (trellis.shape[0] * 16) % _HADAMARD_BLOCK
                        or (trellis.shape[1] * 16) % _HADAMARD_BLOCK
                    ):
                        raise ValueError(
                            f"Invalid EXL3 MoE tensors for expert={expert_id}, "
                            f"projection={shard_id}"
                        )

    def get_fused_moe_quant_config(
        self, layer: RoutedExperts
    ) -> FusedMoEQuantConfig | None:
        del layer
        return None

    @property
    def topk_indices_dtype(self) -> torch.dtype | None:
        return torch.long

    def apply(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: SharedExperts | None,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        del shared_experts, shared_experts_input
        # Bailing-style MoE clamps the SwiGLU in later layers:
        #   act = min(silu(gate), L) * clamp(up, -L, L)
        # with a per-layer L carried on the layer as swiglu_limit.
        swiglu_limit = 0.0
        if layer.activation == MoEActivation.SWIGLUSTEP:
            swiglu_limit = float(getattr(layer, "swiglu_limit", 0.0) or 0.0)
        elif layer.activation != MoEActivation.SILU:
            raise NotImplementedError(
                "EXL3 MoE supports SiLU and SWIGLUSTEP, got "
                f"{layer.activation}"
            )
        if layer.expert_map is not None:
            raise NotImplementedError("EXL3 MoE expert maps/EPLB are not supported")
        if layer.apply_router_weight_on_input:
            raise NotImplementedError(
                "EXL3 MoE does not support router weights applied on input"
            )

        original_shape = x.shape[:-1]
        original_dtype = x.dtype
        x_2d = x.reshape(-1, x.shape[-1]).contiguous()
        ids = topk_ids.reshape(x_2d.shape[0], -1).contiguous()
        weights = topk_weights.reshape_as(ids).to(torch.float32).contiguous()
        x_2d = x_2d.to(torch.float16)
        ids = ids.to(torch.long)
        weights = weights.to(torch.float16)
        output = torch.zeros(
            (x_2d.shape[0], layer.hidden_size),
            dtype=torch.float32,
            device=x.device,
        )
        # Slot form: one row per routing slot, one matrix per slot, fixed shape
        # for a fixed token count and top-k. Decode uses it for the speedup;
        # graph capture additionally requires it, because the grouped form
        # below reads segment bounds back to the host.
        if torch.cuda.is_current_stream_capturing() or ids.shape[0] == 1:
            # One mgemm per token row: K slots, fixed shape for a fixed top-k.
            # Folding all rows into one mgemm would size its diagonal buffers
            # as (rows*K)**2, and the grouped form below reads segment bounds
            # back to the host, which a capture stream cannot do.
            results = []
            for row in range(int(ids.shape[0])):
                slot_ids = ids[row]
                slots = int(slot_ids.numel())
                # The kernel reads a dense (1, S, K) buffer, so the repeated
                # input must be materialised (expand would keep a zero stride).
                rows = x_2d[row : row + 1].expand(slots, -1).contiguous().unsqueeze(0)
                gate = self._bundle_by_ids(layer, "w13", "w1", slot_ids, rows)
                up = self._bundle_by_ids(layer, "w13", "w3", slot_ids, rows)
                if swiglu_limit > 0:
                    hidden = torch.clamp(
                        torch.nn.functional.silu(gate), max=swiglu_limit
                    ) * torch.clamp(up, -swiglu_limit, swiglu_limit)
                else:
                    hidden = torch.nn.functional.silu(gate) * up
                down = self._bundle_by_ids(
                    layer, "w2", "w2", slot_ids, hidden.unsqueeze(0)
                )
                valid = (slot_ids >= 0).unsqueeze(-1).to(down.dtype)
                results.append(
                    (down * valid * weights[row].unsqueeze(-1))
                    .to(torch.float32)
                    .sum(0)
                )
            output = (
                results[0].unsqueeze(0) if len(results) == 1 else torch.stack(results)
            )
            output = output.reshape(*original_shape, output.shape[-1])
            return output if output.dtype == original_dtype else output.to(original_dtype)

        # Group routed tokens by expert once per layer. The previous form tested
        # every expert against every slot, which is 512 device syncs per layer
        # even when only eight experts are active; sorting turns that into one
        # argsort plus one pass over the experts that actually own tokens.
        # Experts are still visited in ascending id order and accumulated with
        # one index_add_ each, so the summation order (and the result) is the
        # same as the scan it replaces.
        num_slots = ids.shape[1]
        num_experts = int(layer.local_num_experts)
        flat_ids = ids.reshape(-1)
        # Padding and dropped routes arrive as -1. Park them in a sentinel
        # bucket past the last expert: they sort to the end, contribute a zero
        # weight, and never form a segment of their own. Everything up to the
        # host read of the segment bounds is a device tensor, so the layout is
        # one stable sort plus one bincount instead of a unique scan.
        bucket_ids = torch.where(flat_ids >= 0, flat_ids, num_experts)
        order = torch.argsort(bucket_ids, stable=True)
        token_ids_all = order // num_slots
        route_ids_all = order % num_slots
        route_weights_all = weights[token_ids_all, route_ids_all]
        # Fixed length num_experts + 1 whether or not the sentinel is used, so
        # the shape does not depend on the routing decision.
        counts = torch.bincount(
            bucket_ids[order], minlength=num_experts + 1
        )[:num_experts]
        # Only experts that own rows form a segment, and the segment bounds are
        # cumulative row counts over that same subset, so ids and bounds stay
        # aligned one-to-one.
        active_mask = counts > 0
        active_counts = counts[active_mask]
        bounds = active_counts.cumsum(0).tolist()
        active_ids = torch.nonzero(active_mask, as_tuple=False).flatten().tolist()
        num_valid = int(active_counts.sum())
        offset = 0
        # Decode: one slot per expert. Bundle all active experts into three
        # mgemm launches (gate, up, down) instead of three launches *per
        # expert, paying E x E tiny rows for it.
        counts_list = active_counts.tolist()
        if (
            ids.shape[0] <= 64
            and 1 <= num_valid <= 64
            and all(c == 1 for c in counts_list)
            and os.environ.get("HERETIC_EXL3_MOE_BUNDLE", "1") != "0"
        ):
            token_ids = order[:num_valid] // num_slots
            route_ids = order[:num_valid] % num_slots
            rows = x_2d.index_select(0, token_ids).unsqueeze(0)
            gate = self._bundle_experts(layer, "w13", "w1", active_ids, rows)
            up = self._bundle_experts(layer, "w13", "w3", active_ids, rows)
            if swiglu_limit > 0:
                hidden = torch.clamp(
                    torch.nn.functional.silu(gate), max=swiglu_limit
                ) * torch.clamp(up, -swiglu_limit, swiglu_limit)
            else:
                hidden = torch.nn.functional.silu(gate) * up
            expert_output = self._bundle_experts(
                layer, "w2", "w2", active_ids, hidden.unsqueeze(0)
            )
            route_weight = route_weights_all[:num_valid].unsqueeze(-1)
            output.index_add_(
                0,
                token_ids,
                (expert_output * route_weight).to(torch.float32),
            )
            output = output.reshape(*original_shape, output.shape[-1])
            return output if output.dtype == original_dtype else output.to(original_dtype)

        # Grouped prefill tier: every expert owning more than one routed row goes
        # through the batched reconstruct path, which dequantises a group of
        # experts once and runs one batched GEMM per projection. One-row experts
        # stay on the per-expert path below, where a group gains nothing.
        recon = getattr(layer, "_exl3_batch_recon", None)
        if recon is not None and num_valid > 1:
            from exllamav3.modules.moe_batch_recon import plan_groups

            count_of = dict(zip(active_ids, counts_list))
            heavy = [
                e
                for e, c in zip(active_ids, counts_list)
                if _RECON_MIN_ROWS <= c <= recon.max_rows
            ]
            if heavy:
                groups = plan_groups(heavy, lambda e: count_of[e], recon.cap)
                starts_all = [0]
                for c in counts.tolist():
                    starts_all.append(starts_all[-1] + c)
                token_ids_all = order[:num_valid] // num_slots
                y_ext = torch.cat(
                    [
                        x_2d,
                        torch.zeros(
                            (1, x_2d.shape[1]), dtype=x_2d.dtype, device=x_2d.device
                        ),
                    ]
                )
                tok_ext = torch.cat(
                    [
                        token_ids_all,
                        torch.full(
                            (1,), x_2d.shape[0], dtype=torch.long, device=x_2d.device
                        ),
                    ]
                )
                w_ext = torch.cat(
                    [
                        route_weights_all[:num_valid],
                        torch.zeros((1,), dtype=torch.float16, device=x_2d.device),
                    ]
                )
                grouped = torch.zeros(
                    (x_2d.shape[0] + 1, layer.hidden_size),
                    dtype=torch.float32,
                    device=x_2d.device,
                )
                for grp in groups:
                    recon.run_group(
                        y_ext,
                        grouped,
                        tok_ext,
                        w_ext,
                        grp,
                        [starts_all[e] for e in grp],
                        [count_of[e] for e in grp],
                    )
                output += grouped[: x_2d.shape[0]]
                handled = set().union(*groups)
            else:
                handled = set()
        else:
            handled = set()

        for expert_id, end in zip(active_ids, bounds):
            if expert_id in handled:
                offset = end
                continue
            selection = order[offset:end]
            offset = end
            token_ids = selection // num_slots
            route_ids = selection % num_slots
            expert_input = x_2d.index_select(0, token_ids)
            gate = self._apply_expert(layer, "w13", expert_input, expert_id, "w1")
            up = self._apply_expert(layer, "w13", expert_input, expert_id, "w3")
            if swiglu_limit > 0:
                hidden = torch.clamp(
                    torch.nn.functional.silu(gate), max=swiglu_limit
                ) * torch.clamp(up, -swiglu_limit, swiglu_limit)
            else:
                hidden = torch.nn.functional.silu(gate) * up
            expert_output = self._apply_expert(layer, "w2", hidden, expert_id, "w2")
            route_weight = weights[token_ids, route_ids].unsqueeze(-1)
            output.index_add_(
                0,
                token_ids,
                (expert_output * route_weight).to(torch.float32),
            )
        output = output.reshape(*original_shape, output.shape[-1])
        return output if output.dtype == original_dtype else output.to(original_dtype)

    def apply_monolithic(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        router_logits: torch.Tensor,
        input_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del layer, x, router_logits, input_ids
        raise NotImplementedError("EXL3 MoE uses vLLM's external router")

    def _bundle_experts(
        self,
        layer: RoutedExperts,
        group: str,
        shard_id: str,
        experts: list[int],
        x_rows: torch.Tensor,
    ) -> torch.Tensor:
        """Apply one projection of several experts in a single mgemm launch.

        x_rows is (1, E, K): row i is the input of expert experts[i]. The
        kernel runs every matrix over every row, so the diagonal holds the
        per-expert results; the off-diagonal rows are discarded. At decode the
        row count equals the expert count, so the waste is E x E tiny rows
        against E x E x K x N of work either way.
        """
        ext = _load_exl3_ext()
        if not hasattr(ext, "exl3_mgemm"):
            raise RuntimeError("exllamav3_ext does not export exl3_mgemm")

        trellis = []
        suh = []
        svh = []
        mcg_flags = set()
        mul1_flags = set()
        for expert_id in experts:
            key = (int(expert_id), shard_id)
            trellis.append(getattr(layer, f"{group}_trellis").exl3_tensors[key])
            suh.append(getattr(layer, f"{group}_suh").exl3_tensors[key])
            svh.append(getattr(layer, f"{group}_svh").exl3_tensors[key])
            mcg_flags.add(key in getattr(layer, f"{group}_mcg").exl3_tensors)
            mul1_flags.add(key in getattr(layer, f"{group}_mul1").exl3_tensors)
        if len(mcg_flags) != 1 or len(mul1_flags) != 1:
            raise RuntimeError("EXL3 expert bundle mixes codebooks")
        n = int(svh[0].numel())
        for t in trellis:
            if t.shape[1] * 16 != n:
                raise RuntimeError("EXL3 expert bundle mixes output widths")

        e = len(experts)
        out = torch.empty((e, e, n), dtype=torch.float16, device=x_rows.device)
        x_had = torch.empty(
            (e, e, x_rows.shape[-1]), dtype=torch.float16, device=x_rows.device
        )

        def ptrs(tensors):
            return torch.tensor(
                [t.data_ptr() for t in tensors],
                dtype=torch.int64,
                device=x_rows.device,
            )

        ext.exl3_mgemm(
            x_rows,
            ptrs(trellis),
            out,
            ptrs(suh),
            x_had,
            ptrs(svh),
            None,
            None,
            int(self.quant_config.bits),
            -1,
            mcg_flags.pop(),
            mul1_flags.pop(),
            -1,
            -1,
            0,
            1,
            None,
            None,
        )
        idx = torch.arange(e, device=x_rows.device)
        return out[idx, idx]

    @staticmethod
    def _expert_ptr_table(
        layer: RoutedExperts, group: str, shard_id: str
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Device pointer tables for every expert of one projection.

        Built once per layer. Indexing them with the routed expert ids is a
        device gather, so decode has no host-side per-expert work and stays
        capturable.
        """
        key = f"_ptr_{group}_{shard_id}"
        cached = getattr(layer, key, None)
        if cached is not None:
            return cached
        trellis = getattr(layer, f"{group}_trellis").exl3_tensors
        suh = getattr(layer, f"{group}_suh").exl3_tensors
        svh = getattr(layer, f"{group}_svh").exl3_tensors
        device = getattr(layer, f"{group}_trellis").device
        count = int(layer.local_num_experts)
        cached = (
            torch.tensor(
                [trellis[(e, shard_id)].data_ptr() for e in range(count)],
                dtype=torch.int64,
                device=device,
            ),
            torch.tensor(
                [suh[(e, shard_id)].data_ptr() for e in range(count)],
                dtype=torch.int64,
                device=device,
            ),
            torch.tensor(
                [svh[(e, shard_id)].data_ptr() for e in range(count)],
                dtype=torch.int64,
                device=device,
            ),
        )
        setattr(layer, key, cached)
        return cached

    def _bundle_by_ids(
        self,
        layer: RoutedExperts,
        group: str,
        shard_id: str,
        slot_ids: torch.Tensor,
        rows: torch.Tensor,
    ) -> torch.Tensor:
        """One mgemm over the experts named by slot_ids; diagonal only.

        rows is (1, S, K) with the same input on every row and matrix i is the
        expert of slot i, so out[i, i] is slot i's projection. Every index is a
        device gather: no Python per-expert work and fixed shapes for a fixed
        top-k.
        """
        t_table, suh_table, svh_table = self._expert_ptr_table(
            layer, group, shard_id
        )
        if slot_ids.numel() == 0:
            raise ValueError("EXL3 decode bundle has no slots")
        # Dummy/profile batches route padding rows to -1. Clamping keeps the
        # gather in range without a host sync; the caller masks those rows.
        slot_ids = slot_ids.clamp_min(0)
        mcg_flags = {
            (e, shard_id) in getattr(layer, f"{group}_mcg").exl3_tensors
            for e in range(int(layer.local_num_experts))
        }
        mul1_flags = {
            (e, shard_id) in getattr(layer, f"{group}_mul1").exl3_tensors
            for e in range(int(layer.local_num_experts))
        }
        if len(mcg_flags) != 1 or len(mul1_flags) != 1:
            raise RuntimeError("EXL3 expert bundle mixes codebooks")

        slots = int(slot_ids.numel())
        n = int(getattr(layer, f"{group}_svh").exl3_tensors[(0, shard_id)].numel())
        ext = _load_exl3_ext()
        out = torch.empty(
            (slots, slots, n), dtype=torch.float16, device=rows.device
        )
        x_had = torch.empty(
            (slots, slots, rows.shape[-1]),
            dtype=torch.float16,
            device=rows.device,
        )
        ext.exl3_mgemm(
            rows,
            t_table.index_select(0, slot_ids),
            out,
            suh_table.index_select(0, slot_ids),
            x_had,
            svh_table.index_select(0, slot_ids),
            None,
            None,
            int(self.quant_config.bits),
            -1,
            mcg_flags.pop(),
            mul1_flags.pop(),
            -1,
            -1,
            0,
            1,
            None,
            None,
        )
        idx = torch.arange(slots, device=rows.device)
        return out[idx, idx]

    @staticmethod
    def _apply_expert(
        layer: RoutedExperts,
        group: str,
        x: torch.Tensor,
        expert_id: int,
        shard_id: str,
    ) -> torch.Tensor:
        key = (expert_id, shard_id)
        trellis = getattr(layer, f"{group}_trellis").exl3_tensors[key]
        packed_k = trellis.shape[0] * 16
        if x.shape[-1] > packed_k:
            raise ValueError(
                f"EXL3 MoE input width {x.shape[-1]} exceeds packed K={packed_k}"
            )
        if x.shape[-1] < packed_k:
            x = torch.nn.functional.pad(x, (0, packed_k - x.shape[-1]))
        output = _exl3_gemm(
            x,
            trellis,
            getattr(layer, f"{group}_suh").exl3_tensors[key],
            getattr(layer, f"{group}_svh").exl3_tensors[key],
            key in getattr(layer, f"{group}_mcg").exl3_tensors,
            key in getattr(layer, f"{group}_mul1").exl3_tensors,
        )
        logical_n = (
            layer.hidden_size
            if shard_id == "w2"
            else layer.exl3_intermediate_size_per_partition
        )
        if output.shape[-1] < logical_n:
            raise ValueError(
                f"EXL3 MoE packed N={output.shape[-1]} is below logical N={logical_n}"
            )
        return output[..., :logical_n]


__all__ = ["Exl3Config", "Exl3LinearMethod", "Exl3MoEMethod"]
