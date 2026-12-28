# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Byte-packed hybrid KV cache grouping for ERNIE 5.5 on vLLM 0.35.

Stock _get_packed_kv_cache_groups() splits the 37 tiny HCA compressed layers
into several small groups that are still charged at the largest group page.
Packing single-page-size buckets to fill the anchor block cuts per-request KV
memory substantially with no kernel change. Ported from the v0.32 Spark runtime
kv_cache_packing patch.
"""

from collections import defaultdict

from vllm.utils.math_utils import cdiv
from vllm.v1.core import kv_cache_planning as kcp
from vllm.v1.kv_cache_interface import KVCacheGroup

ERNIE_MODEL_TYPES = ("ernie5_5_moe", "ernie5_5_moe_mtp")


def _is_ernie_config(vllm_config) -> bool:
    model_config = getattr(vllm_config, "model_config", None)
    hf_config = getattr(model_config, "hf_config", None)
    return getattr(hf_config, "model_type", None) in ERNIE_MODEL_TYPES


def _group_bytes(groups, vllm_config) -> int:
    layout = vllm_config.cache_config.get_resolved_kv_cache_layout()
    bytes_per_block = kcp._get_kv_cache_bytes_per_block(groups, layout)
    total_blocks = sum(
        group.max_allocated_blocks_per_request(vllm_config) for group in groups
    )
    return bytes_per_block * total_blocks


def _make_group(layer_configs, names):
    return KVCacheGroup.from_layers({name: layer_configs[name] for name in names})


def install_kv_cache_packing_patch() -> None:
    orig = kcp._get_packed_kv_cache_groups
    if getattr(orig, "_ernie5_byte_packed", False):
        return

    def _byte_packed_groups(vllm_config, layer_configs):
        if not _is_ernie_config(vllm_config):
            return orig(vllm_config, layer_configs)

        stock_groups = orig(vllm_config, layer_configs)
        if not stock_groups:
            return stock_groups

        buckets = kcp._bucket_layers(layer_configs)
        if len(buckets) <= 1:
            return stock_groups

        mixed_buckets = []
        single_buckets = []
        for bucket in buckets:
            page_size_layers = defaultdict(list)
            for name, layer_config in bucket.items():
                page_size_layers[layer_config.spec.page_size_bytes].append(name)
            balanced = len(set(map(len, page_size_layers.values()))) == 1
            if balanced and len(page_size_layers) > 1:
                mixed_buckets.append((bucket, page_size_layers))
            else:
                single_buckets.append((bucket, page_size_layers, balanced))

        if not mixed_buckets or not single_buckets:
            return stock_groups

        min_mixed_repeats = min(
            len(next(iter(psl.values()))) for _, psl in mixed_buckets
        )
        max_splits = 2
        cand_splits = [
            k
            for k in range(1, min(max_splits, min_mixed_repeats) + 1)
            if all(len(next(iter(psl.values()))) % k == 0 for _, psl in mixed_buckets)
        ]
        if not cand_splits:
            cand_splits = [1]

        best_groups = stock_groups
        best_bytes = _group_bytes(stock_groups, vllm_config)

        for k_split in cand_splits:
            groups = []
            mixed_max_page = 0
            ok = True
            for bucket, psl in mixed_buckets:
                pattern_repeats = list(zip(*psl.values()))
                per_g = len(pattern_repeats) // k_split
                for g_i in range(k_split):
                    rep_slice = pattern_repeats[g_i * per_g : (g_i + 1) * per_g]
                    g_names = [name for rep in rep_slice for name in rep]
                    groups.append(_make_group(layer_configs, g_names))
                    mixed_max_page = max(
                        mixed_max_page,
                        sum(
                            layer_configs[n].spec.page_size_bytes for n in g_names
                        ),
                    )
            if not groups:
                continue

            anchor_bytes = mixed_max_page
            for bucket, _, _ in single_buckets:
                anchor_bytes = max(
                    anchor_bytes,
                    max(lc.spec.page_size_bytes for lc in bucket.values()),
                )

            for bucket, psl, _ in single_buckets:
                if len(psl) == 1:
                    layer_page = next(iter(psl.keys()))
                    items = list(bucket.keys())
                    layers_per_group = max(1, anchor_bytes // layer_page)
                    ng = cdiv(len(items), layers_per_group)
                    base_sz, rem = divmod(len(items), ng)
                    pos = 0
                    for g_i in range(ng):
                        sz = base_sz + (1 if g_i < rem else 0)
                        chunk = items[pos : pos + sz]
                        pos += sz
                        groups.append(_make_group(layer_configs, chunk))
                else:
                    groups.append(_make_group(layer_configs, list(bucket)))

            try:
                cand_bytes = _group_bytes(groups, vllm_config)
            except Exception:
                continue
            if cand_bytes < best_bytes:
                best_bytes = cand_bytes
                best_groups = groups

        if best_groups is not stock_groups:
            logger = __import__("logging").getLogger(__name__)
            logger.info(
                "ERNIE byte-packed KV groups: %d -> %d groups, max_len=%d, "
                "per-request KV %.2f GiB -> %.2f GiB",
                len(stock_groups),
                len(best_groups),
                vllm_config.model_config.max_model_len,
                _group_bytes(stock_groups, vllm_config) / 1024**3,
                best_bytes / 1024**3,
            )
        return best_groups

    _byte_packed_groups._ernie5_byte_packed = True  # type: ignore[attr-defined]
    kcp._get_packed_kv_cache_groups = _byte_packed_groups
