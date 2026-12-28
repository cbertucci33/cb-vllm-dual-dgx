# SPDX-License-Identifier: Apache-2.0
"""Compatibility shim: no external tensor metadata provider is installed."""

from __future__ import annotations


def current_tensor_metadata_provider():
    """Return the active metadata provider, or None to use header prescan."""
    return None
