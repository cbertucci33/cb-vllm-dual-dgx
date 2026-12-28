# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ERNIE 5.5 hybrid HCA/DSA model (``Ernie5_5_MoeForCausalLM``)."""

from vllm.platforms import current_platform

if current_platform.is_rocm() or current_platform.is_xpu():
    raise NotImplementedError("ERNIE 5.5 only supports NVIDIA GPUs.")


def _enable_deep_gemm_sm121() -> None:
    """Re-enable DeepGEMM on SM121 for ERNIE 5.5.

    vLLM 0.35 disables DeepGEMM for SM121 in the platform layer, but the
    HCA output projection calls DeepGEMM's grouped FP8 einsum unconditionally
    and v0.32 ran the same path on GB10. This module is only imported when an
    ERNIE architecture is resolved, so other models are unaffected.
    """
    if not current_platform.is_cuda() or not current_platform.is_device_capability(121):
        return
    from vllm.utils.deep_gemm import (
        DeepGemmQuantScaleFMT,
        is_deep_gemm_e8m0_used,
        is_deep_gemm_supported,
    )

    cls = type(current_platform)
    if getattr(cls, "_ernie5_deep_gemm_sm121", False):
        return
    original = current_platform.support_deep_gemm

    def support_deep_gemm(c):
        return original() or c.is_device_capability(121)

    cls.support_deep_gemm = classmethod(support_deep_gemm)
    cls._ernie5_deep_gemm_sm121 = True
    is_deep_gemm_supported.cache_clear()
    is_deep_gemm_e8m0_used.cache_clear()
    DeepGemmQuantScaleFMT._oracle_cache = None


_enable_deep_gemm_sm121()

from .dspark import Ernie5_5DSparkForCausalLM  # noqa: E402
from .model import Ernie5_5ForCausalLM  # noqa: E402
from .mtp import Ernie5_5MTP  # noqa: E402

__all__ = [
    "Ernie5_5DSparkForCausalLM",
    "Ernie5_5ForCausalLM",
    "Ernie5_5MTP",
]
