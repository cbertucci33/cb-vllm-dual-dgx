#!/usr/bin/env python3
"""Shape-derived MXFP4 Marlin expert repack (handles non-gated w13 layout).

Generic kernel fix (spark-vllm-docker eugr update, applies to all
architectures): the 0.35 helper assumed a gated layout; upstream derives the
layout from the actual weight shapes instead.
"""

from __future__ import annotations

import sys
from pathlib import Path

TARGET_REL = Path(
    "vllm/model_executor/layers/quantization/utils/marlin_utils_fp4.py"
)
MARKER = "spark-vllm-docker: shape-derived MXFP4 Marlin prep"

FUNC = '''

# spark-vllm-docker: shape-derived MXFP4 Marlin prep
def prepare_moe_mxfp4_layer_for_marlin(layer, w13, w2, w13_scale, w2_scale, w13_bias, w2_bias):
    """Repack MXFP4 MoE weights and scales for Marlin (gated or not)."""
    import torch

    group_size = 32
    e = w13.shape[0]
    w13_n, w13_k = w13.shape[1], w13.shape[2] * 2
    w2_n, w2_k = w2.shape[1], w2.shape[2] * 2
    param_dtype = layer.params_dtype

    assert w13.shape == (e, w13_n, w13_k // 2)
    assert w2.shape == (e, w2_n, w2_k // 2)
    w13 = _repack_marlin_experts(w13, w13_n, w13_k)
    w2 = _repack_marlin_experts(w2, w2_n, w2_k)

    def permute_scales(scales, size_n, size_k):
        scales = scales.view(torch.float8_e8m0fnu).to(param_dtype)
        outs = []
        for i in range(e):
            ms = marlin_permute_scales(
                s=scales[i].T, size_k=size_k, size_n=size_n, group_size=group_size
            )
            outs.append(mxfp4_marlin_process_scales(ms))
        return torch.cat([x.unsqueeze(0) for x in outs], 0)

    w13_scale = permute_scales(w13_scale, w13_n, w13_k)
    w2_scale = permute_scales(w2_scale, w2_n, w2_k)

    def permute_bias(bias):
        if bias is None:
            return None
        bias = bias.to(param_dtype)
        outs = [
            marlin_permute_bias(bias[i]).unsqueeze(0) for i in range(e)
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
'''


def main() -> None:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    target = root / TARGET_REL
    if not target.is_file():
        raise SystemExit(f"patch_vllm_marlin_mxfp4_prep: missing {target}")
    text = target.read_text()
    if MARKER in text:
        print("marlin_mxfp4_prep already patched")
        return
    target.write_text(text + FUNC)
    print("patched", target)


if __name__ == "__main__":
    main()

