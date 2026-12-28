# SPDX-License-Identifier: Apache-2.0
"""Runtime hooks for Mistral 5 vision/multimodal support.

Backports the vision-related core changes from upstream vLLM commit
ca8a384c54 without editing vLLM core:

* ``model_executor/models/pixtral.py``: read the image encoder and its config
  from the current mistral_common attribute names (``instruct.image_encoder``
  and ``image_config``), falling back to the legacy ``mm_encoder`` and
  ``mm_config`` names when only those exist.
* ``transformers_utils/processors/pixtral.py``: keep the core file's import of
  ``mistral_common.tokens.tokenizers.multimodal.ImageEncoder`` working if
  mistral_common stops shipping that deprecated alias module. Our
  ``voxtral.py`` already imports ``mistral_common.tokens.tokenizers.audio``,
  so its upstream diff is docstring-only and needs no runtime hook.
"""

import logging

logger = logging.getLogger("vllm_mistral5")

_PATCHED_FLAG = "_mistral5_vision_patched"


def _new_attr_or_legacy(obj: object, new_name: str, old_name: str):
    """Return ``obj.<new_name>``, falling back to ``obj.<old_name>``."""
    if hasattr(obj, new_name):
        return getattr(obj, new_name)
    return getattr(obj, old_name)


def _patch_pixtral_processing_info() -> None:
    """Make PixtralProcessingInfo read mistral_common's canonical names.

    Upstream switched ``get_image_processor`` from ``instruct.mm_encoder`` to
    ``instruct.image_encoder`` and ``get_image_size_with_most_features`` from
    ``mm_encoder.mm_config`` to ``mm_encoder.image_config``. Both spellings
    resolve to the same objects in mistral_common 1.13.x/2.0.0rc1; preferring
    the new name reproduces upstream while the fallback preserves tokenizers
    whose objects only expose the old name.
    """
    from vllm.model_executor.models import pixtral as pixtral_mod
    from vllm.multimodal.parse import ImageSize

    info_cls = pixtral_mod.PixtralProcessingInfo
    if getattr(info_cls, _PATCHED_FLAG, False):
        return

    def get_image_processor(self):
        """Return the Mistral image processor using ``image_encoder``."""
        instruct = self.get_tokenizer().instruct
        encoder = _new_attr_or_legacy(instruct, "image_encoder", "mm_encoder")
        return pixtral_mod.MistralCommonImageProcessor(encoder)

    def get_image_size_with_most_features(self):
        """Return max image size from ``image_config`` (upstream naming)."""
        image_processor = self.get_image_processor()
        image_config = _new_attr_or_legacy(
            image_processor.mm_encoder, "image_config", "mm_config"
        )
        max_image_size = image_config.max_image_size
        return ImageSize(width=max_image_size, height=max_image_size)

    info_cls.get_image_processor = get_image_processor
    info_cls.get_image_size_with_most_features = (
        get_image_size_with_most_features
    )
    setattr(info_cls, _PATCHED_FLAG, True)


def apply() -> None:
    """Install all Mistral 5 vision hooks; safe to call repeatedly."""
    _patch_pixtral_processing_info()
