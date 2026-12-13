"""Smoke run of SFT end to end, on this machine, with a tiny randomly initialised DeepSeek-OCR-2 and a stand-in tokenizer
(no downloads): records -> length-bucketed loader -> batch adapter -> LoRA model that also trains the vision side
-> a few optimizer steps with gradient checkpointing and validation -> a final checkpoint.

It shows that the pieces still fit together; it says nothing about quality, speed or GPU memory (for those:
`modal run modal_app.py::probe`). To watch the losses:

    .venv/bin/python -m pytest tests/test_smoke.py -s -o log_cli=true --log-cli-level=INFO
"""
import json

import torch
from PIL import Image
from transformers import DeepseekOcr2Config, DeepseekOcr2ForConditionalGeneration

from train.examples.dataset import make_loader
from train.processors import DatasetProcessor, DeepSeekOCRV2Transform, deepseek_v2_batch_adapter
from train.processors.deepseekOcr import IMAGE_TOKEN_ID
from train.training.model import DeepSeekOCR
from train.training.sft import SFTConfig, train_single

from .test_deepseek_ocr import StubTokenizer
from .test_derive import _record

STEPS = 3


def _tiny_model() -> DeepSeekOCR:
    """The real architecture, a few thousand times smaller. One dense and one mixture-of-experts decoder layer,
    as in the real model; the vocabulary stays large enough for the image placeholder id."""
    config = DeepseekOcr2Config(
        image_token_id=IMAGE_TOKEN_ID,
        text_config=dict(vocab_size=129280, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=4, n_routed_experts=8, num_experts_per_tok=2,
                         moe_intermediate_size=32, mlp_layer_types=["dense", "sparse"], max_position_embeddings=8192),
        vision_config=dict(
            sam_config=dict(hidden_size=32, num_hidden_layers=1, num_attention_heads=4, global_attn_indexes=[0],
                            downsample_channels=[32, 64], output_channels=16),
            encoder_config=dict(hidden_size=64, intermediate_size=64, num_hidden_layers=1, num_attention_heads=4,
                                num_key_value_heads=4)))
    model = DeepSeekOCR(DeepseekOcr2ForConditionalGeneration(config), vision_trained=True)
    model.add_lora(r=4, alpha=4, dropout=0.05)
    assert model.enable_grad_checkpointing()
    return model


def test_sft_smoke_run(tmp_path):
    torch.manual_seed(0)
    Image.new("RGB", (760, 1000), "white").save(tmp_path / "p.png")
    for split in ("train", "val"):
        (tmp_path / f"{split}.jsonl").write_text(json.dumps(_record()))
    transform = DeepSeekOCRV2Transform(tokenizer=StubTokenizer(), mode="base", max_length=4096, fixed_length=False)

    def loader(split: str, draws: int):
        return make_loader(tmp_path, split, DatasetProcessor(preset="structured"), transform=transform,
                           batch_tokens=8192, max_batch_size=2, samples_per_document=draws)

    model = _tiny_model()
    before = {name: p.detach().cpu().clone() for name, p in model.named_parameters() if p.requires_grad}
    out_dir = tmp_path / "out"
    cfg = SFTConfig(epochs=1, grad_accum=1, precision="fp32", log_every=1, save_every_steps=0, tensorboard=False,
                    out_dir=str(out_dir), loss_weighting="token", max_steps=STEPS, reports=False,
                    batch_adapter=deepseek_v2_batch_adapter, val_loader=loader("val", 2))

    result = train_single(model, loader("train", 8), lambda params: torch.optim.AdamW([p for _, p in params], lr=1e-3),
                          cfg=cfg)

    assert result == {"step": STEPS, "skipped": 0}                  # no step lost to a NaN or infinite gradient
    changed = [name for name, p in model.named_parameters() if p.requires_grad and not torch.equal(p.detach().cpu(), before[name])]
    assert any("lora_" in name for name in changed)                 # the language side learns...
    assert any("vision_tower" in name for name in changed)          # ...and so does the vision side
    assert list(out_dir.glob("*final*.pt"))
