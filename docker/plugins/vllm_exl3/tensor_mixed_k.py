# SPDX-License-Identifier: Apache-2.0
"""Compatibility shim: optional tensor-level mixed-K store is disabled."""

from __future__ import annotations


def tensor_mixed_k_enabled() -> bool:
    """Tensor-level mixed-K is an opt-in feature; default is off."""
    return False


def create_mixed_weights(*args, **kwargs):
    raise RuntimeError("EXL3 tensor-level mixed-K support is not available")


def apply_mixed_reference(*args, **kwargs):
    raise RuntimeError("EXL3 tensor-level mixed-K support is not available")
