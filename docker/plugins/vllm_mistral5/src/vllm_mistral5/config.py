# SPDX-License-Identifier: Apache-2.0
"""Mistral 5 PreTrainedConfig used by the Mistral config-format adapter.

Lives in the plugin package so worker processes can unpickle the config
without the plugin having been registered first.
"""

from transformers import PreTrainedConfig


class Mistral5Config(PreTrainedConfig):
    """PreTrainedConfig subclass for Mistral 5 with per-layer MoE lookup.

    Mistral 5 interleaves dense, no-FFN, and MoE blocks across the trunk, so
    `first_k_dense_replace` alone cannot identify which layers are MoE for
    `ModelConfig.get_total_num_moe_layers` / EPLB accounting.
    """

    model_type = "mistral5"

    def is_moe_layer(self, layer_idx: int) -> bool:
        """Whether block ``layer_idx`` is a MoE block."""
        ffn_types = getattr(self, "ffn_layer_types", None)
        if ffn_types is not None and 0 <= layer_idx < len(ffn_types):
            return ffn_types[layer_idx] == "moe"
        return False
