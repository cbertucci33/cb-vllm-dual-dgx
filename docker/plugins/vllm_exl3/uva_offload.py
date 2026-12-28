# SPDX-License-Identifier: Apache-2.0
"""Compatibility shim for the optional UVA expert offload helper."""

from __future__ import annotations

import os


def uva_expert_offload_required() -> bool:
    return os.environ.get("VLLM_EXL3_REQUIRE_UVA_EXPERTS", "0") == "1"
