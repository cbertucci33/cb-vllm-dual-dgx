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

import importlib
import logging
import sys
import types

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


def _ensure_legacy_multimodal_import_path() -> None:
    """Keep the deprecated multimodal module name importable.

    Core ``processors/pixtral.py`` imports ``ImageEncoder`` from
    ``mistral_common.tokens.tokenizers.multimodal`` while upstream moved that
    import to ``mistral_common.tokens.tokenizers.image``. Current
    mistral_common releases ship the legacy module as a re-export shim, so
    nothing is changed there. If a future release removes it, register a
    module alias exposing the canonical attributes.
    """
    try:
        image_mod = importlib.import_module(
            "mistral_common.tokens.tokenizers.image"
        )
    except ImportError:
        logger.debug(
            "mistral_common image module unavailable; "
            "skipping legacy import shim"
        )
        return

    if not hasattr(image_mod, "ImageEncoder"):
        logger.debug(
            "mistral_common image module has no ImageEncoder; "
            "skipping legacy import shim"
        )
        return

    legacy_name = "mistral_common.tokens.tokenizers.multimodal"
    try:
        legacy_mod = importlib.import_module(legacy_name)
    except ModuleNotFoundError:
        legacy_mod = types.ModuleType(legacy_name)
        legacy_mod.__doc__ = (
            "Compatibility alias for mistral_common.tokens.tokenizers.image"
        )

        def __getattr__(name: str, _module=image_mod):
            return getattr(_module, name)

        legacy_mod.__getattr__ = __getattr__  # type: ignore[attr-defined]
        sys.modules[legacy_name] = legacy_mod
        parent_name, _, child_name = legacy_name.rpartition(".")
        parent_mod = importlib.import_module(parent_name)
        setattr(parent_mod, child_name, legacy_mod)
        logger.debug("installed mistral_common legacy multimodal alias")
    else:
        if not hasattr(legacy_mod, "ImageEncoder"):
            legacy_mod.ImageEncoder = image_mod.ImageEncoder


def apply() -> None:
    """Install all Mistral 5 vision hooks; safe to call repeatedly."""
    _patch_pixtral_processing_info()
    _ensure_legacy_multimodal_import_path()
