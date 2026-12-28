# SPDX-License-Identifier: Apache-2.0
"""Correct merged EXL3 projections whose shard mix vllm_exl3 cannot build.

Trigger is a layout, not a model: a merged column-parallel linear under EXL3
where at least one shard is a plain (dense bf16) checkpoint tensor, or where
EXL3 would have to pad a shard's per-rank width to its 128 tile.

GLM 5.9 is the case that hits it: q|k|v are EXL3 trellis, b (64 rows) and
f_a/g_a (128 rows, replicated) are dense bf16 tensors, all merged into one
linear. This plugin keeps the quantized shards in the merged parent and gives
the dense ones their own unquantized linears, then re-interleaves the outputs
in the original order.

Which shards are dense comes from the checkpoint's own declaration: the pack's
`original_quantization_config.modules_to_not_convert` list names every module
stored dense (model.layers.N.self_attn.b_proj, .f_a_proj, .g_a_proj, ...).
Any shard EXL3 declares bf16 via non_routed_exl3 (bf16_shards) counts too, and
so does any shard whose per-rank width would need EXL3's 128-wide padding.

vllm_exl3 binds param.weight_loader = self._load_exl3 inside its own
create_weights and rebinds it in several places, so wrapping the parameter
attribute is lost. The quant method's loader is wrapped instead: every one of
those bindings stores the same callable.
"""

from __future__ import annotations

from typing import Any

import torch

from vllm.logger import init_logger
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    ReplicatedLinear,
)

logger = init_logger(__name__)

_EXL3_TILE = 128
_APPLIED = False

# Merge order of the checkpoint components, per vllm.models.glm5next and the
# fused pack's stacked_params_mapping (common/model.py).
_SHARD_NAMES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "b_proj",
    "f_a_proj",
    "g_a_proj",
)


def _debug() -> bool:
    import os

    return bool(os.environ.get("GLM5NEXT_FIX_DEBUG"))


def _is_exl3(quant_config: Any) -> bool:
    name = type(quant_config).__name__.lower() if quant_config is not None else ""
    return "exl3" in name


def _bf16_shards(quant_config: Any, prefix: str) -> set[int]:
    getter = getattr(quant_config, "_bf16_shards_for", None)
    if getter is None:
        return set()
    try:
        return {int(i) for i in getter(prefix)}
    except Exception:
        return set()


def _ledger_covered(quant_config: Any, base: str) -> set[str] | None:
    """Component names the pack's ledger declares EXL3-quantized.

    Exl3Config derives `non_routed_exl3.layers` from the pack's
    tensor_storage ledger: exactly the prefixes stored as exl3. Matching on
    the trailing layer path ignores namespace differences between the ledger
    (model.layers.N) and the vLLM prefix (language_model.model.layers.N).
    Returns None when the ledger has nothing for this module.
    """
    nr = getattr(quant_config, "non_routed_exl3", None)
    if not isinstance(nr, dict):
        return None
    layers = nr.get("layers")
    if not isinstance(layers, dict) or not layers:
        return None
    tail = ".".join(base.split(".")[-3:])
    covered: set[str] = set()
    for key in layers:
        key = str(key)
        for name in _SHARD_NAMES:
            suffix = f"{tail}.{name}"
            if key == suffix or key.endswith("." + suffix):
                covered.add(name)
    return covered or None


def _dense_shards(quant_config: Any, prefix: str) -> set[int]:
    """Shard ids whose checkpoint tensor is stored dense (bf16), not EXL3."""
    dense = set(_bf16_shards(quant_config, prefix))
    base = prefix.rsplit(".", 1)[0]
    covered = _ledger_covered(quant_config, base)
    if covered is not None:
        for index, name in enumerate(_SHARD_NAMES):
            if name not in covered:
                dense.add(index)
    return dense


def _local_width(size: int, shard: int, replicated: tuple[int, ...], tp_size: int) -> int:
    if shard in replicated:
        return int(size)
    return int(size) // max(int(tp_size), 1)


def _needs_split(
    input_size: int,
    output_sizes: list[int],
    replicated_shard_ids: tuple[int, ...],
    tp_size: int,
    quant_config: Any,
    prefix: str,
) -> str | None:
    if not _is_exl3(quant_config) or len(output_sizes) <= 1:
        return None
    dense = _dense_shards(quant_config, prefix)
    if dense:
        return f"dense shards {sorted(dense)}"
    unaligned = []
    if input_size % _EXL3_TILE:
        unaligned.append(("in", int(input_size)))
    for index, size in enumerate(output_sizes):
        local = _local_width(size, index, replicated_shard_ids, tp_size)
        if local % _EXL3_TILE:
            unaligned.append((index, local))
    if unaligned:
        return f"padding needed for shards {unaligned} (tp_size={tp_size})"
    return None


def make_split_cls(orig_cls):
    class SplitMergedEXL3Linear(orig_cls):  # type: ignore[misc, valid-type]
        def __init__(
            self,
            input_size: int,
            output_sizes: list[int],
            replicated_shard_ids: tuple[int, ...] = (),
            tp_size: int = 1,
            bias: bool = False,
            quant_config=None,
            prefix: str = "",
            **kwargs,
        ) -> None:
            self._sizes = list(output_sizes)
            self._replicated = tuple(replicated_shard_ids)
            self._tp_size = int(tp_size)
            self._prefix = prefix

            dense = _dense_shards(quant_config, prefix)
            self._plain_ids = sorted(
                i
                for i, size in enumerate(self._sizes)
                if i in dense
                or _local_width(size, i, self._replicated, self._tp_size) % _EXL3_TILE
            )
            self._quant_ids = [
                i for i in range(len(self._sizes)) if i not in self._plain_ids
            ]
            if not self._quant_ids:
                raise RuntimeError(
                    f"glm5next-fix: nothing left to quantize for {prefix}"
                )
            self._to_parent = {ckpt: pos for pos, ckpt in enumerate(self._quant_ids)}
            if _debug():
                logger.info(
                    "glm5next-fix: %s sizes=%s replicated=%s tp=%d -> plain=%s quant=%s",
                    prefix,
                    self._sizes,
                    self._replicated,
                    self._tp_size,
                    self._plain_ids,
                    self._quant_ids,
                )

            super().__init__(
                input_size,
                [self._sizes[i] for i in self._quant_ids],
                replicated_shard_ids=tuple(
                    pos
                    for pos, ckpt in enumerate(self._quant_ids)
                    if ckpt in self._replicated
                ),
                tp_size=tp_size,
                bias=bias,
                quant_config=quant_config,
                prefix=prefix,
                **kwargs,
            )

            # Wrap the parent's loaders before the plain modules exist, so only
            # EXL3's per-shard loaders are routed (the plain modules keep vLLM's
            # own loader, which takes no shard id).
            self._wrap_quant_loader()

            self._plain_modules = torch.nn.ModuleDict()
            self._plain_by_id: dict[int, torch.nn.Module] = {}
            for i in self._plain_ids:
                cls = (
                    ReplicatedLinear
                    if i in self._replicated
                    else ColumnParallelLinear
                )
                self._plain_modules[str(i)] = cls(
                    input_size,
                    self._sizes[i],
                    bias=bias,
                    quant_config=None,
                    prefix=f"{prefix}.plain{i}",
                )
                self._plain_by_id[i] = self._plain_modules[str(i)]

            # ReplicatedLinear has output_size (not output_size_per_partition);
            # ColumnParallelLinear has output_size_per_partition.
            merged_width = self.output_size_per_partition
            self.output_size_per_partition = merged_width + sum(
                getattr(m, "output_size_per_partition", m.output_size)
                for m in self._plain_by_id.values()
            )

        # ---- loading -------------------------------------------------
        def create_weights(self, *args, **kwargs):
            # EXL3 installs its per-parameter loaders here, so wrap the
            # quant method again once they exist.
            super().create_weights(*args, **kwargs)
            self._wrap_quant_loader()

        def _route(self, shard_id):
            if not isinstance(shard_id, int):
                return None
            return self._plain_by_id.get(shard_id)

        def _parent_id(self, shard_id):
            if not isinstance(shard_id, int):
                return shard_id
            return self._to_parent.get(shard_id, shard_id)

        def _wrap_param_loader(self, param) -> None:
            orig = getattr(param, "weight_loader", None)
            if orig is None or getattr(orig, "_glm5next_split", False):
                return

            owner = self

            def routed(p, loaded_weight, loaded_shard_id=None, *a, **kw):
                if _debug():
                    logger.info(
                        "glm5next-fix: load %s shard=%r shape=%s",
                        owner._prefix,
                        loaded_shard_id,
                        tuple(loaded_weight.shape),
                    )
                module = owner._route(loaded_shard_id)
                if module is not None:
                    return module.weight.weight_loader(module.weight, loaded_weight)
                return orig(p, loaded_weight, owner._parent_id(loaded_shard_id), *a, **kw)

            routed._glm5next_split = True  # type: ignore[attr-defined]
            param.weight_loader = routed

        def _wrap_quant_loader(self) -> None:
            # EXL3's dense-linear loaders are closures bound per parameter
            # (vllm_exl3 Exl3LinearMethod._make_weight_loader), not a method on
            # the quant method: param.weight_loader is what the model's
            # load_weights calls. Wrap every parameter once the loaders exist.
            for param in self.parameters():
                self._wrap_param_loader(param)

        # ---- compute -------------------------------------------------
        def _local_size(self, shard: int) -> int:
            return _local_width(self._sizes[shard], shard, self._replicated, self._tp_size)

        def forward(self, x: torch.Tensor):
            merged, bias = super().forward(x)
            widths = [self._local_size(i) for i in self._quant_ids]
            chunks = []
            offset = 0
            for width in widths:
                chunks.append(merged[:, offset : offset + width])
                offset += width
            by_id = dict(zip(self._quant_ids, chunks))

            parts = []
            for i in range(len(self._sizes)):
                module = self._plain_by_id.get(i)
                if module is not None:
                    parts.append(module(x)[0])
                else:
                    parts.append(by_id[i])
            return torch.cat(parts, dim=-1), bias

    return SplitMergedEXL3Linear


_VISION_FUSED_DUP = None
_ACTIVE_QUANT_CONFIG = None


def _patch_vision() -> None:
    """Load the pack's EXL3 vision tower into vLLM's fused vision modules.

    The pack stores blocks.N.attn.{q,k,v}_proj as EXL3 tensors while the vLLM
    vision attention builds one QKVParallelLinear named qkv_proj, and the
    tower's mapper only knows the `.attn.q.` spelling. Register the `_proj`
    spelling as stacked shards and drop the pack's leftover bf16 qkv duplicate.
    """
    global _VISION_FUSED_DUP
    try:
        from vllm.models.glm5next.common.multimodal import Glm5NextVisionTransformer
        from vllm.model_executor.models.utils import WeightsMapper
    except Exception:
        return
    if getattr(Glm5NextVisionTransformer, "_glm5next_vision_patched", False):
        return
    import re

    _VISION_FUSED_DUP = re.compile(r"\.attn\.qkv\.(weight|bias)$")
    added = WeightsMapper(
        orig_to_new_stacked={
            # Parameter names follow the module attribute (self.qkv), not the
            # quant prefix (.qkv_proj), so stack onto .attn.qkv.
            ".attn.q_proj.": (".attn.qkv.", "q"),
            ".attn.k_proj.": (".attn.qkv.", "k"),
            ".attn.v_proj.": (".attn.qkv.", "v"),
        }
    )
    old_mapper = getattr(Glm5NextVisionTransformer, "hf_to_vllm_mapper", None)
    Glm5NextVisionTransformer.hf_to_vllm_mapper = (
        (old_mapper | added) if old_mapper is not None else added
    )

    # This pack (glm-steam v2) quantizes the vision tower too (vision_bits 6):
    # every vision linear is EXL3 trellis, with only a leftover bf16 qkv
    # duplicate. vLLM hardcodes quant_config=None for the tower (it expects a
    # bf16 vision tower), so hand the active EXL3 config to the tower while the
    # multimodal model is being built.
    global _ACTIVE_QUANT_CONFIG
    _ACTIVE_QUANT_CONFIG = None

    try:
        from vllm.models.glm5next.common.model import (
            Glm5NextForConditionalGeneration as _Glm5Vlm,
        )

        import functools

        orig_vlm_init = _Glm5Vlm.__init__

        @functools.wraps(orig_vlm_init)
        def vlm_init(self, *args, **kwargs):
            global _ACTIVE_QUANT_CONFIG
            vllm_config = kwargs.get("vllm_config")
            if vllm_config is None and args:
                vllm_config = args[0]
            prev = _ACTIVE_QUANT_CONFIG
            _ACTIVE_QUANT_CONFIG = getattr(vllm_config, "quant_config", None)
            try:
                return orig_vlm_init(self, *args, **kwargs)
            finally:
                _ACTIVE_QUANT_CONFIG = prev

        _Glm5Vlm.__init__ = vlm_init  # type: ignore[method-assign]
    except Exception:
        pass

    import functools

    orig_vis_init = Glm5NextVisionTransformer.__init__

    @functools.wraps(orig_vis_init)
    def vis_init(self, *args, **kwargs):
        active = _ACTIVE_QUANT_CONFIG
        if active is not None and _is_exl3(active):
            if "quant_config" in kwargs:
                if kwargs["quant_config"] is None:
                    kwargs["quant_config"] = active
            elif len(args) >= 4:
                if args[3] is None:
                    args = args[:3] + (active,) + args[4:]
            else:
                kwargs.setdefault("quant_config", active)
        return orig_vis_init(self, *args, **kwargs)

    Glm5NextVisionTransformer.__init__ = vis_init  # type: ignore[method-assign]

    orig_load = Glm5NextVisionTransformer.load_weights

    def load_weights(self, weights):
        def filtered():
            for item in weights:
                if _VISION_FUSED_DUP.search(item[0]):
                    continue
                yield item

        return orig_load(self, filtered())

    Glm5NextVisionTransformer.load_weights = load_weights  # type: ignore[method-assign]
    Glm5NextVisionTransformer._glm5next_vision_patched = True  # type: ignore[attr-defined]


def _patch_mtp() -> None:
    """Quantized MTP eh_proj: the pack stores it EXL3, vLLM builds nn.Linear.

    Glm5NextMultiTokenPredictorLayer makes eh_proj a plain nn.Linear, which has
    no EXL3 parameters to receive the pack's eh_proj trellis. Swap in a
    ReplicatedLinear (named `eh_proj` so the parameter paths match) when the
    active quant config is EXL3.
    """
    try:
        from vllm.models.glm5next.common import mtp as mtp_mod
        from vllm.model_executor.layers.linear import ReplicatedLinear
    except Exception:
        return
    cls = getattr(mtp_mod, "Glm5NextMultiTokenPredictorLayer", None)
    if cls is None or getattr(cls, "_glm5next_mtp_patched", False):
        return
    import functools

    class _EhProjLinear(ReplicatedLinear):
        def forward(self, x):
            out, _ = super().forward(x)
            return out

    orig_init = cls.__init__

    @functools.wraps(orig_init)
    def init(self, vllm_config, prefix="", *args, **kwargs):
        orig_init(self, vllm_config, prefix, *args, **kwargs)
        qc = getattr(vllm_config, "quant_config", None)
        if qc is not None and _is_exl3(qc):
            hidden = int(self.config.hidden_size)
            self.eh_proj = _EhProjLinear(
                hidden * 2,
                hidden,
                bias=False,
                quant_config=qc,
                prefix=f"{prefix}.eh_proj",
            )
        return None

    cls.__init__ = init  # type: ignore[method-assign]
    cls._glm5next_mtp_patched = True  # type: ignore[attr-defined]


def _instrument_exl3_linear() -> None:
    """Fix EXL3's dense-linear loaders for replicated layers, and log failures.

    vllm_exl3's dense-linear loader narrows every non-row-parallel linear by
    TP, assuming it is column-parallel (output sharded). A ReplicatedLinear is
    not sharded on any rank, so its full-width trellis/svh tensors were
    narrowed and rejected at TP>1. Run those layers with TP geometry 1.
    """
    try:
        from vllm_exl3.exl3 import Exl3LinearMethod
    except Exception:
        return
    from vllm.model_executor.layers.linear import ReplicatedLinear

    orig = Exl3LinearMethod._make_weight_loader
    if getattr(orig, "_glm5next_instrumented", False):
        return

    def wrapped(
        self,
        suffix,
        n_shards,
        output_partition_sizes,
        is_row_parallel,
        bf16_shards,
        layer=None,
        is_qkv_parallel=False,
    ):
        fn = orig(
            self,
            suffix,
            n_shards,
            output_partition_sizes,
            is_row_parallel,
            bf16_shards,
            layer,
            is_qkv_parallel,
        )
        replicated = isinstance(layer, ReplicatedLinear) and not is_row_parallel

        def loader(param, loaded_weight, loaded_shard_id=None):
            saved: dict[str, Any] = {}
            if replicated:
                for attr, value in (("tp_rank", 0), ("tp_size", 1)):
                    if hasattr(layer, attr):
                        saved[attr] = getattr(layer, attr)
                    setattr(layer, attr, value)
            try:
                return fn(param, loaded_weight, loaded_shard_id)
            except Exception:
                logger.error(
                    "glm5next-fix: EXL3 load failed prefix=%s suffix=%s shard=%r "
                    "shape=%s n_shards=%d outs=%s row=%s",
                    getattr(layer, "prefix", None),
                    suffix,
                    loaded_shard_id,
                    tuple(getattr(loaded_weight, "shape", ())),
                    n_shards,
                    output_partition_sizes,
                    is_row_parallel,
                )
                raise
            finally:
                if replicated:
                    for attr in ("tp_rank", "tp_size"):
                        if attr in saved:
                            setattr(layer, attr, saved[attr])
                        else:
                            try:
                                delattr(layer, attr)
                            except AttributeError:
                                pass

        return loader

    wrapped._glm5next_instrumented = True  # type: ignore[attr-defined]
    Exl3LinearMethod._make_weight_loader = wrapped

    # EXL3 treats every non-row-parallel linear as column-parallel and narrows
    # by TP. A ReplicatedLinear keeps full width on every rank, so stamp it as
    # TP1 for the whole quant-method lifecycle (create_weights and apply too,
    # not just weight loading).
    import functools

    orig_create = Exl3LinearMethod.create_weights

    @functools.wraps(orig_create)
    def create_weights(self, layer, *args, **kwargs):
        if isinstance(layer, ReplicatedLinear):
            layer.tp_rank = 0
            layer.tp_size = 1  # _replicated_tp1
        return orig_create(self, layer, *args, **kwargs)

    Exl3LinearMethod.create_weights = create_weights  # type: ignore[method-assign]


def _norm_bits(value: Any) -> Any:
    """Bit width as int when integral, else float (half-integer EXL3 K)."""
    number = float(value)
    return int(number) if number.is_integer() else number


def _add_fused_mla_coverage(quant_config: Any) -> None:
    """Cover the fused MLA dual projection the pack stores unfused.

    The pack's tensor_storage ledger names `self_attn.q_a_proj` and
    `self_attn.kv_a_proj_with_mqa` as EXL3, and Exl3Config derives its
    non_routed coverage from exactly those names. The model fuses the pair into
    `self_attn.fused_qkv_a_proj`, which the derived set does not name, so the
    fused linear was built unquantized and the EXL3 tensors had no parameter to
    load into. Mirror upstream's `.qkv_proj` rule for the MLA pair.
    """
    nr = getattr(quant_config, "non_routed_exl3", None)
    if not isinstance(nr, dict):
        return
    layers = nr.get("layers")
    if not isinstance(layers, dict) or not layers:
        return
    base_bits = _norm_bits(getattr(quant_config, "bits", 4))
    added = 0
    for key in list(layers):
        key = str(key)
        if not key.endswith(".q_a_proj"):
            continue
        base = key[: -len(".q_a_proj")]
        kv = base + ".kv_a_proj_with_mqa"
        if kv not in layers:
            continue
        fused = base + ".fused_qkv_a_proj"
        if fused in layers:
            continue
        bits = max(
            _norm_bits((layers.get(key) or {}).get("bits", base_bits)),
            _norm_bits((layers.get(kv) or {}).get("bits", base_bits)),
        )
        layers[fused] = {"bits": bits}
        added += 1
    if added and _debug():
        logger.info("glm5next-fix: added %d fused_qkv_a_proj coverage entries", added)


def _patch_exl3_config() -> None:
    try:
        from vllm_exl3.exl3 import Exl3Config
    except Exception:
        return
    if getattr(Exl3Config, "_glm5next_fused_coverage", False):
        return
    orig = Exl3Config.from_config.__func__

    def from_config(cls, config):
        inst = orig(cls, config)
        _add_fused_mla_coverage(inst)
        return inst

    Exl3Config.from_config = classmethod(from_config)  # type: ignore[method-assign]

    # The quant config is built (and pickled to the workers) before this plugin
    # registers in the engine processes, so from_config alone is not enough:
    # extend the coverage lookups the model actually calls.
    orig_matches = Exl3Config._matches_non_routed_exl3
    orig_bits = Exl3Config._bits_for_non_routed

    def fused_pair(self, prefix):
        if not str(prefix).endswith(".fused_qkv_a_proj"):
            return None
        nr = getattr(self, "non_routed_exl3", None)
        layers = nr.get("layers") if isinstance(nr, dict) else None
        if not isinstance(layers, dict):
            return None
        base = str(prefix)[: -len(".fused_qkv_a_proj")]
        qa = base + ".q_a_proj"
        kv = base + ".kv_a_proj_with_mqa"
        if qa in layers and kv in layers:
            return (layers.get(qa) or {}, layers.get(kv) or {})
        return None

    def tail_match(self, prefix):
        """Ledger key whose trailing path equals prefix (namespace-free match)."""
        nr = getattr(self, "non_routed_exl3", None)
        layers = nr.get("layers") if isinstance(nr, dict) else None
        if not isinstance(layers, dict) or not layers:
            return None
        prefixes = [str(prefix)]
        # MTP draft layers carry an extra ".mtp_block" segment that the pack's
        # ledger keys do not have.
        if ".mtp_block." in prefixes[0]:
            prefixes.append(prefixes[0].replace(".mtp_block.", "."))
        for key in layers:
            key = str(key)
            for candidate in prefixes:
                if key == candidate or key.endswith("." + candidate):
                    return key
        return None

    def matches(self, prefix):
        if orig_matches(self, prefix):
            return True
        if fused_pair(self, prefix) is not None:
            return True
        return tail_match(self, prefix) is not None

    def bits_for(self, prefix):
        pair = fused_pair(self, prefix)
        if pair is not None and not orig_matches(self, prefix):
            base_bits = _norm_bits(getattr(self, "bits", 4))
            return max(
                _norm_bits(pair[0].get("bits", base_bits)),
                _norm_bits(pair[1].get("bits", base_bits)),
            )
        if not orig_matches(self, prefix):
            key = tail_match(self, prefix)
            if key is not None:
                layers = self.non_routed_exl3.get("layers") or {}
                return _norm_bits((layers.get(key) or {}).get("bits", getattr(self, "bits", 4)))
        return orig_bits(self, prefix)

    Exl3Config._matches_non_routed_exl3 = matches  # type: ignore[method-assign]
    Exl3Config._bits_for_non_routed = bits_for  # type: ignore[method-assign]
    Exl3Config._glm5next_fused_coverage = True  # type: ignore[attr-defined]


def _patch_exl3_physical_k_tuple() -> None:
    """Keep the fused-MoE K tuple in sync with the physical trellis K.

    vllm_exl3.physical_k_compat updates layer._exl3_k to the loaded trellis K
    for a physically uniform layer, but leaves layer._exl3_k_tuple at the
    config bits. The uniform fused dispatch prefers _exl3_k_tuple, so K3/K5
    layers are launched with K=4 and read the wrong trellis width (OOB read on
    K3, shifted decode on K5). Correct it at the fused apply seam.
    """
    try:
        from vllm_exl3 import exl3 as exl3_mod
    except Exception:
        return
    orig = getattr(exl3_mod, "apply_exl3_fused_moe", None)
    if orig is None or getattr(orig, "_glm5next_physical_k_tuple_fixed", False):
        return

    import functools

    @functools.wraps(orig)
    def wrapped(x2d, ids, weights, layer, inners, expert_map, limit=None):
        if not getattr(layer, "_exl3_mixed_k", False):
            phys = getattr(layer, "_exl3_physical_fused_k", None)
            if phys is None:
                vals = set()
                for pack in inners or ():
                    for name in ("gate", "up", "down"):
                        lin = pack.get(name)
                        if lin is None:
                            continue
                        try:
                            k = getattr(lin, "K", None)
                            if k is None:
                                k = _norm_bits(int(lin.trellis.shape[-1]) / 16)
                            vals.add(_norm_bits(k))
                        except Exception:
                            continue
                if len(vals) == 1:
                    phys = next(iter(vals))
            if phys is not None:
                pk = _norm_bits(phys)
                layer._exl3_k = pk
                layer._exl3_k_tuple = (pk, pk, pk)
        return orig(x2d, ids, weights, layer, inners, expert_map, limit)

    wrapped._glm5next_physical_k_tuple_fixed = True  # type: ignore[attr-defined]
    exl3_mod.apply_exl3_fused_moe = wrapped


def _patch_exl3_prescan_offset() -> None:
    """Keep non-EP replicated experts at offset 0 for the trellis shape prescan.

    vllm_exl3 sets layer.starting_expert_offset from the EP group rank even when
    the layer is not expert-parallel (use_ep False; every rank owns all
    experts, TP splits the intermediate dim). Rank 1 then prescans experts
    288..575, misses every real tensor, and falls back to staging all expert
    trellises instead of the arena fast path. Pin 0 when use_ep is false; EP
    layers keep the original rank*num_experts computation.
    """
    try:
        from vllm_exl3 import exl3 as exl3_mod
    except Exception:
        return
    cls = getattr(exl3_mod, "Exl3MoEMethod", None)
    if cls is None or getattr(cls.create_weights, "_glm5next_prescan_offset_fixed", False):
        return

    import functools

    orig = cls.create_weights

    @functools.wraps(orig)
    def create_weights(self, layer, *args, **kwargs):
        if not getattr(layer, "use_ep", False):
            layer.starting_expert_offset = 0
        return orig(self, layer, *args, **kwargs)

    create_weights._glm5next_prescan_offset_fixed = True  # type: ignore[attr-defined]
    cls.create_weights = create_weights  # type: ignore[method-assign]


def _patch_fused_conv1d_loader(kda_module) -> None:
    """Split a fused q|k|v conv1d checkpoint tensor for TP.

    The GLM-Steam pack stores one fused `self_attn.conv1d.weight` with rows
    ordered q_full | k_full | v_full. vLLM's fused-load fallback TP-slices the
    whole tensor contiguously, which puts q/k/v weights into the wrong local
    channels at TP>1. Split each projection section by TP instead, matching the
    [q_local, k_local, v_local] parameter layout the KDA kernel reads.
    """
    orig = getattr(kda_module, "_make_fused_conv1d_weight_loader", None)
    if orig is None or getattr(orig, "_glm5next_fused_conv_fixed", False):
        return

    import functools

    @functools.wraps(orig)
    def make_loader(dims, tp_size, tp_rank):
        base = orig(dims, tp_size, tp_rank)

        def weight_loader(param, loaded_weight, loaded_shard_id=None):
            if loaded_shard_id is None:
                lw = loaded_weight
                if lw.dim() == 2:
                    lw = lw.unsqueeze(1)
                total = sum(dims)
                local_total = sum(d // tp_size for d in dims)
                if (
                    tp_size > 1
                    and lw.shape[0] == total
                    and param.shape[0] == local_total
                ):
                    src_start = 0
                    dst_start = 0
                    for d in dims:
                        local_d = d // tp_size
                        src = src_start + tp_rank * local_d
                        param.data[dst_start : dst_start + local_d].copy_(
                            lw[src : src + local_d]
                        )
                        src_start += d
                        dst_start += local_d
                    return None
            return base(param, loaded_weight, loaded_shard_id)

        return weight_loader

    make_loader._glm5next_fused_conv_fixed = True  # type: ignore[attr-defined]
    kda_module._make_fused_conv1d_weight_loader = make_loader


def patch_attention_module(kda_module) -> None:
    global _APPLIED
    if _APPLIED:
        return
    orig_cls = getattr(kda_module, "_Glm5NextMergedColumnParallelLinear", None)
    if orig_cls is None:
        logger.warning(
            "glm5next-fix: %s has no merged projection class; nothing to patch",
            kda_module.__name__,
        )
        return

    split_cls = make_split_cls(orig_cls)

    class _LayoutGate(orig_cls):  # type: ignore[misc, valid-type]
        def __new__(
            cls,
            input_size,
            output_sizes,
            replicated_shard_ids=(),
            tp_size=1,
            bias=False,
            quant_config=None,
            prefix="",
            **kwargs,
        ):
            sizes = list(output_sizes)
            reason = _needs_split(
                int(input_size),
                sizes,
                tuple(replicated_shard_ids),
                int(tp_size),
                quant_config,
                prefix,
            )
            if _debug():
                logger.info(
                    "glm5next-fix: gate %s sizes=%s tp=%d quant=%s -> %s",
                    prefix,
                    sizes,
                    int(tp_size),
                    type(quant_config).__name__,
                    reason or "no split",
                )
            if reason is not None:
                logger.info_once(
                    "EXL3 merged projection split for %s: %s", prefix, reason
                )
                # __init__ is only invoked automatically when __new__ returns an
                # instance of cls, and this returns the split subclass, so run
                # its constructor here.
                obj = object.__new__(split_cls)
                split_cls.__init__(
                    obj,
                    int(input_size),
                    sizes,
                    tuple(replicated_shard_ids),
                    int(tp_size),
                    bias,
                    quant_config,
                    prefix,
                    **kwargs,
                )
                return obj
            return super().__new__(cls)

    kda_module._Glm5NextMergedColumnParallelLinear = _LayoutGate
    _patch_fused_conv1d_loader(kda_module)
    _patch_exl3_config()
    _instrument_exl3_linear()
    _patch_exl3_physical_k_tuple()
    _patch_exl3_prescan_offset()
    _patch_vision()
    _patch_mtp()
    _APPLIED = True
    logger.info("glm5next-fix: layout-gated EXL3 projection split installed")
