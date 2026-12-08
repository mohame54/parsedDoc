"""Model-specific input transforms and collators, with one shared base.

    from train.processors import create_transform, DatasetProcessor
    transform = create_transform("deepseek-ai/DeepSeek-OCR-2", tokenizer=tok, mode="base", max_length=1280)

Layout:
    base.py          BaseTransform / BaseCollator: the shared template, length rules, padding, to_device
    images.py        page merging and size arithmetic
    mixture.py       DatasetProcessor: task mixing (model-agnostic)
    instruct.py      InstructTransform / InstructCollator: generic chat-template vision-language models
    deepseekOcrV2.py DeepSeek-OCR v1 and v2 (one shared base, one spec per version)

To add a model: subclass BaseTransform, implement `_encode` and `make_collator`, and pass the shared contract
tests in tests/test_processor_base.py.
"""
from __future__ import annotations

from typing import Any

from .base import BaseCollator, BaseTransform, NoFittingExample, PAD_TOKEN, SequenceTooLong, to_device
from .deepseekOcr import (CHAT_TEMPLATE, DeepSeekOCRCollator, DeepSeekOCRTransform, DeepSeekOCRV1Transform,
                            DeepSeekOCRV2Transform, DeepSeekSpec, V1_SPEC, V2_SPEC, deepseek_v2_batch_adapter)
from .images import MERGE_MODES, as_rgb_page, letterbox, merge_page_images, merged_size
from .instruct import InstructCollator, InstructTransform
from .mixture import PRESETS, DatasetProcessor


def model_family(model_id: str | None) -> str:
    """'deepseek-v2', 'deepseek-v1' or 'instruct', from the model id."""
    name = (model_id or "").lower().replace("_", "-")
    if any(marker in name for marker in V2_SPEC.markers):
        return "deepseek-v2"
    if any(marker in name for marker in V1_SPEC.markers):
        return "deepseek-v1"
    return "instruct"


def batch_adapter_for(model_id: str | None):
    """The function that turns the collator's batch into the model's forward arguments, or None when the batch
    already uses the model's own names (generic chat-template models)."""
    family = model_family(model_id)
    if family == "deepseek-v2":
        return deepseek_v2_batch_adapter
    if family == "deepseek-v1":
        raise ValueError("DeepSeek-OCR v1 has no batch adapter yet: use DeepSeek-OCR-2 "
                         "(deepseek-community/DeepSeek-OCR-2)")
    return None


def chat_processor(model_id: str, ocr_mode: str = "base"):
    """The Hugging Face processor of the model, set to build the inputs SFT built. For DeepSeek-OCR-2 that means the
    chat template (it ships without one) and the resolution mode (it cuts pages into tiles unless told not to)."""
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(model_id)
    if model_family(model_id) != "deepseek-v2":
        return processor
    if not processor.chat_template:
        processor.chat_template = CHAT_TEMPLATE
        processor.tokenizer.chat_template = CHAT_TEMPLATE      # TRL looks at the tokenizer's too
    base_size, image_size, crop = V2_SPEC.modes[ocr_mode]
    # tile_size also sets the page view's size when nothing is cropped, so it follows the mode too
    mode = {"crop_to_patches": crop, "size": {"height": base_size, "width": base_size}, "tile_size": image_size}
    # The class's own call defaults beat anything set on the image processor, and TRL passes no image options, so the
    # mode has to go into every call. The class keeps its name: a saved processor must load as the original one.
    original = type(processor)

    def call(self, *args: Any, **kwargs: Any):
        out = original.__call__(self, *args, **{**mode, **kwargs})
        if not crop:
            out.pop("num_local_patches", None)     # all zeros without tiles, and TRL's forward pass rejects the name
        return out

    processor.__class__ = type(original.__name__, (original,), {"__call__": call})
    return processor


def create_transform(model_id: str | None, **kwargs: Any) -> BaseTransform:
    """The transform for a model id. kwargs go to the chosen class (tokenizer / processor, mode, max_length, ...)."""
    family = model_family(model_id)
    if family == "deepseek-v2":
        return DeepSeekOCRV2Transform(model_id=model_id, **kwargs)
    if family == "deepseek-v1":
        return DeepSeekOCRV1Transform(model_id=model_id, **kwargs)
    return InstructTransform(model_id=model_id, **kwargs)


__all__ = [
    "BaseTransform", "BaseCollator", "NoFittingExample", "SequenceTooLong", "PAD_TOKEN", "to_device",
    "InstructTransform", "InstructCollator",
    "DeepSeekOCRTransform", "DeepSeekOCRV1Transform", "DeepSeekOCRV2Transform", "DeepSeekOCRCollator",
    "DeepSeekSpec", "V1_SPEC", "V2_SPEC", "deepseek_v2_batch_adapter", "batch_adapter_for",
    "DatasetProcessor", "PRESETS",
    "MERGE_MODES", "as_rgb_page", "letterbox", "merge_page_images", "merged_size",
    "create_transform", "model_family", "chat_processor", "CHAT_TEMPLATE",
]
