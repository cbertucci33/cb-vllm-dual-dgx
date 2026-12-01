# SPDX-License-Identifier: Apache-2.0
"""Bandwidth-optimal bf16 GEMV for the LM head at M=1.

The target LM head is read once per drafted token by the DFly drafter
(hy_v4/common/dfly_speculator.py:_sample_step). At M=1 the projection is a
pure weight-streaming problem, and cuBLAS picks a GEMM kernel that reaches
~180 GB/s of the ~273 GB/s this part can sustain. A trivial one-row-per-program
Triton GEMV measures 1.47 ms vs 2.04 ms for F.linear at (60416, 3072) bf16
(252 vs 179 GB/s) on GB10.
"""

import torch

try:
    import triton
    import triton.language as tl

    _HAVE_TRITON = True
except ImportError:  # pragma: no cover
    _HAVE_TRITON = False


if _HAVE_TRITON:

    @triton.jit
    def _gemv_kernel(
        W, X, Y, N, K,
        BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            mask = (offs_n[:, None] < N) & (offs_k[None, :] < K)
            w = tl.load(W + offs_n[:, None] * K + offs_k[None, :], mask=mask, other=0.0)
            xv = tl.load(X + offs_k, mask=offs_k < K, other=0.0)
            acc += tl.sum(w.to(tl.float32) * xv[None, :].to(tl.float32), axis=1)
        tl.store(Y + offs_n, acc.to(Y.dtype.element_ty), mask=offs_n < N)


def head_gemv(weight: torch.Tensor, x: torch.Tensor, out_dtype: torch.dtype | None = None):
    """y = weight @ x for a single row. Returns None when not applicable."""
    if not _HAVE_TRITON:
        return None
    if weight.dim() != 2 or x.dim() != 1:
        return None
    if weight.dtype != torch.bfloat16 or x.dtype != torch.bfloat16:
        return None
    if not (weight.is_cuda and x.is_cuda and weight.is_contiguous() and x.is_contiguous()):
        return None
    n, k = weight.shape
    if n == 0 or k == 0 or x.numel() != k:
        return None
    out = torch.empty(n, dtype=out_dtype or torch.bfloat16, device=weight.device)
    _gemv_kernel[(triton.cdiv(n, 1),)](
        weight, x, out, n, k, BLOCK_N=1, BLOCK_K=512, num_warps=4
    )
    return out
