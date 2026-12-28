# SPDX-License-Identifier: Apache-2.0
"""Architecture-gated Ling 3.2 Air EXL3 compatibility hooks.

Ported from the pre-restore fork fix (commit 2cb4146d30): EXL3 Ling
checkpoints store one fused qkv matrix and one fused conv1d tensor; the model
builds a MergedColumnParallelLinear qkv_proj and separate q/k/v conv1d
parameters.  These wrappers only touch ling's own module symbols/classes.
"""

from __future__ import annotations

from typing import Any

_APPLIED = False


def _exl3_prefix_covered(quant_config: Any, prefix: str) -> bool:
    if quant_config is None:
        return False
    for cand in (prefix, prefix.replace(".self_attn", ".attention")):
        matcher = getattr(quant_config, "_matches_non_routed_exl3", None)
        if callable(matcher):
            try:
                if matcher(cand):
                    return True
            except Exception:
                pass
        nr = getattr(quant_config, "non_routed_exl3", None)
        layers = nr.get("layers", {}) if isinstance(nr, dict) else {}
        if isinstance(layers, dict) and cand in layers:
            return True
    return False


def _exl3_fused_qkv(quant_config: Any, prefix: str) -> bool:
    for cand in (prefix, prefix.replace(".self_attn", ".attention")):
        if _exl3_prefix_covered(quant_config, f"{cand}.qkv_proj") and not (
            _exl3_prefix_covered(quant_config, f"{cand}.qkvb_proj")
        ):
            return True
    return False


def apply() -> None:
    global _APPLIED
    if _APPLIED:
        return
    _APPLIED = True

    import vllm.model_executor.models.bailing_moe_v3 as bm
    from vllm.model_executor.layers.linear import ColumnParallelLinear

    orig_excluded = bm._is_fp8_module_excluded

    if not getattr(orig_excluded, "_ling_exl3_wrapped", False):

        def _is_fp8_module_excluded(quant_config: Any, prefix: str) -> bool:
            if orig_excluded(quant_config, prefix):
                return True
            if prefix.endswith(".b_proj"):
                attn_prefix = prefix[: -len(".b_proj")]
                return _exl3_fused_qkv(quant_config, attn_prefix)
            return False

        _is_fp8_module_excluded._ling_exl3_wrapped = True
        bm._is_fp8_module_excluded = _is_fp8_module_excluded

    orig_merged = bm.MergedColumnParallelLinear

    if not getattr(orig_merged, "_ling_exl3_gate", False):

        class _MergedColumnParallelLinearGate:
            _ling_exl3_gate = True

            def __new__(cls, input_size, output_sizes, **kwargs):
                prefix = str(kwargs.get("prefix", ""))
                quant_config = kwargs.get("quant_config")
                if (
                    len(output_sizes) == 3
                    and len(set(output_sizes)) == 1
                    and prefix.endswith(".qkv_proj")
                    and _exl3_fused_qkv(
                        quant_config, prefix[: -len(".qkv_proj")]
                    )
                ):
                    return ColumnParallelLinear(
                        input_size,
                        3 * output_sizes[0],
                        bias=bool(kwargs.get("bias", False)),
                        quant_config=quant_config,
                        prefix=prefix,
                    )
                return orig_merged(input_size, output_sizes, **kwargs)

        bm.MergedColumnParallelLinear = _MergedColumnParallelLinearGate

    orig_load = bm.BailingMoeV3ForCausalLM.load_weights

    if not getattr(orig_load, "_ling_exl3_conv", False):

        def load_weights(self, weights):
            param_names = {
                n for n, _ in self.named_parameters(remove_duplicate=False)
            }

            def transformed():
                for name, weight in weights:
                    if name.endswith(".self_attn.conv1d.weight"):
                        rows = getattr(weight, "shape", [0])[0]
                        base = name[: -len("conv1d.weight")]
                        targets = (
                            base + "q_conv1d.weight",
                            base + "k_conv1d.weight",
                            base + "v_conv1d.weight",
                        )
                        if (
                            weight.dim() >= 2
                            and rows % 3 == 0
                            and all(t in param_names for t in targets)
                        ):
                            third = rows // 3
                            yield from zip(
                                targets, weight.split(third, dim=0)
                            )
                            continue
                    yield name, weight

            return orig_load(self, transformed())

        load_weights._ling_exl3_conv = True
        bm.BailingMoeV3ForCausalLM.load_weights = load_weights

