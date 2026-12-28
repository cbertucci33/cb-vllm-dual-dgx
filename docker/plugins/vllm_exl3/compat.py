# SPDX-License-Identifier: Apache-2.0
"""Generic EXL3 compatibility fixes (quant plugin scope; all EXL3 models)."""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger("vllm.vllm_exl3")


def _norm_bits(value: Any) -> Any:
    number = float(value)
    return int(number) if number.is_integer() else number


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




def install() -> None:
    try:
        _instrument_exl3_linear()
        _patch_exl3_physical_k_tuple()
        _patch_exl3_prescan_offset()
    except Exception:
        logger.exception("vllm_exl3: compat install failed")
