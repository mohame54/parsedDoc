"""The CPU-testable parts of train/rl/cli.py: the data rows, the reward adapter and the config filter. The TRL trainer
itself is not exercised here."""
import collections
import dataclasses
import json
import random

import pytest

from PIL import Image

from train.rl.cli import (build_rows, completion_text, load_rows, reward_function, supported_kwargs, to_dataset_row,
                      write_rows)
from train.examples.answer_format import wrap_answer
from train.evaluation.scoring import schema_from_prompt

SCHEMA = {"type": "object", "properties": {"name": {"type": ["string", "null"]}, "total": {"type": ["number", "null"]}},
          "required": ["name", "total"], "additionalProperties": False}
REF = {"name": "Ana Lopez", "total": 12.5}
PROMPT = "Extract the data.\n\nJSON Schema:\n" + json.dumps(SCHEMA)
LINES = [{"text": "Ana Lopez", "box_px": [20, 20, 160, 44]}, {"text": "12.5", "box_px": [20, 70, 80, 94]}]


def item(i=0, pages=1, label=None):
    return {"id": f"doc:{i}#extract_to_schema0", "prompt": PROMPT, "label": label or json.dumps(REF),
            "images": [Image.new("RGB", (300, 200), (255, 255, 255)) for _ in range(pages)]}


RICH_FIELDS = {"name": "Ana Lopez", "city": "Springfield", "street": "Maple Avenue", "phone": "555 0143",
               "email": "ana at example", "total": 12.5}
RICH_SCHEMA = {"type": "object", "properties": {k: {"type": ["number", "null"] if k == "total" else ["string", "null"]}
                                                for k in RICH_FIELDS},
               "required": list(RICH_FIELDS), "additionalProperties": False}
RICH_LINES = [{"text": str(v), "box_px": [20, 20 + 40 * n, 200, 44 + 40 * n]} for n, v in enumerate(RICH_FIELDS.values())]


def _striped():
    from PIL import ImageDraw
    img = Image.new("RGB", (300, 300), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    for line in RICH_LINES:
        x0, y0, x1, y1 = line["box_px"]
        draw.rectangle((x0 + 4, y0 + 6, x1 - 4, y1 - 6), fill=(0, 0, 0))
    return img


def _reads(image):
    """A pixel-level fake OCR: a line is read when its box is exactly as drawn (that is, not masked)."""
    from PIL import ImageChops
    original = _striped()
    return " ".join(line["text"] for line in RICH_LINES
                    if ImageChops.difference(image.crop(tuple(line["box_px"])), original.crop(tuple(line["box_px"]))).getbbox() is None)


def rich_item(i=0):
    """A page with six fields OCR reads (unless a mask hides one), so unreadable fields can exist (see rl_data.MIN_CONTROLS)."""
    return {"id": f"doc:{i}#extract_to_schema0", "label": json.dumps(RICH_FIELDS), "images": [_striped()],
            "prompt": "Extract the data.\n\nJSON Schema:\n" + json.dumps(RICH_SCHEMA)}


def build_rich(tmp_path, items, **kw):
    return build_rows(items, tmp_path, ocr_lines=lambda im: RICH_LINES, ocr_text=_reads, level="off",
                      **{"p_degrade": 0.0, "p_clean": 0.0, **kw})


def build(tmp_path, items, **kw):
    return build_rows(items, tmp_path, ocr_lines=lambda im: LINES, ocr_text=lambda im: "", level="strong", **kw)


def test_build_rows_saves_images_and_the_reward_metadata(tmp_path):
    rows = build(tmp_path, [item(0), item(1)])
    assert len(rows) == 2 and (tmp_path / rows[0]["image"]).exists()
    row = rows[0]
    assert json.loads(row["reference"]) == REF and isinstance(row["upright"], float)
    assert set(json.loads(row["states"])) == {"name", "total"}
    assert schema_from_prompt(row["prompt"]) == json.loads(row["prompt_schema"])


def test_multi_page_and_implausible_references_are_left_out(tmp_path):
    bad = json.dumps({"name": "x", "total": 1, "date": "2094-04-28"})
    rows = build(tmp_path, [item(0, pages=2), item(1, label=bad), item(2)])
    assert [r["id"] for r in rows] == ["doc:2#extract_to_schema0"]


def test_rows_round_trip_and_become_trl_rows(tmp_path):
    rows = build(tmp_path, [item(0)])
    write_rows(rows, tmp_path)
    loaded = load_rows(tmp_path)
    assert loaded == rows
    out = to_dataset_row(loaded[0], tmp_path)
    assert out["prompt"][0]["content"][0] == {"type": "image"} and out["image"].endswith(".png")
    assert "id" not in out and out["reference"] == loaded[0]["reference"]


def test_completion_text_handles_strings_and_chat_messages():
    assert completion_text("abc") == "abc"
    assert completion_text([{"role": "assistant", "content": "abc"}]) == "abc"
    assert completion_text([{"role": "assistant", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}]) == "ab"
    assert completion_text(None) == ""


def test_the_reward_function_scores_each_completion_with_its_own_row():
    from train.examples.answer_format import AnswerSpec, wrap_schema
    spec = AnswerSpec("value", "confidence", "percent", None, "rotation")
    schema = wrap_schema(SCHEMA, spec)
    states = json.dumps({"name": "answerable", "total": "answerable"})
    good = wrap_answer(REF, SCHEMA, spec, upright=90)
    wrong = wrap_answer({"name": "Zed", "total": 99}, SCHEMA, spec, upright=90)
    cols = {"reference": [json.dumps(REF)] * 4, "spec": [json.dumps(spec.to_dict())] * 3 + [""],
            "states": [states] * 4, "tags": ["{}"] * 4, "upright": [90.0] * 4,
            "prompt_schema": [json.dumps(schema)] * 3 + [""]}
    scores = reward_function(completions=[[{"role": "assistant", "content": good}], wrong, "not json",
                                          json.dumps(REF)], **cols)
    assert scores[0] == 1.0                       # exact values, sure confidence, right rotation, valid schema
    assert 0.0 < scores[1] < scores[0]            # valid JSON but wrong values
    assert scores[2] == 0.0                       # not JSON
    assert scores[3] == 1.0                       # the same row in the plain format (spec "" -> no extended terms)


def test_unknown_config_settings_are_dropped_not_fatal():
    @dataclasses.dataclass
    class Config:
        lr: float = 1.0
        beta: float = 0.0
    assert supported_kwargs(Config, {"lr": 2.0, "loss_type": "dapo", "beta": 0.1}) == {"lr": 2.0, "beta": 0.1}


# ---- tracking, reports and checkpoints of the RL run ------------------------------------------------------

def _columns(rows):
    return {k: [r[k] for r in rows] for k in ("reference", "spec", "states", "tags", "upright", "prompt_schema")}


def _plain_rows(n=3):
    states = json.dumps({"name": "answerable", "total": "answerable"})
    return {"reference": [json.dumps(REF)] * n, "spec": [""] * n, "states": [states] * n, "tags": ["{}"] * n,
            "upright": [0.0] * n, "prompt_schema": [""] * n}


def test_the_tracker_scores_like_the_plain_function_and_keeps_every_component():
    from train.rl.cli import RewardTracker
    tracker = RewardTracker()
    cols = _plain_rows(3)
    completions = [json.dumps(REF), json.dumps({"name": "Ana Lopes", "total": 12.5}), "not json"]
    scores = tracker(completions=completions, **cols)
    assert scores == reward_function(completions=completions, **cols) and tracker.__name__ == "reward_rl"
    metrics = tracker.drain()
    assert metrics["reward/valid_json"] == pytest.approx(2 / 3) and "reward/content" in metrics
    assert metrics["quality/exact_accuracy_answerable"] == pytest.approx(0.75)      # 3 of 4 readable fields exactly right
    assert tracker.drain() == {}                                                     # drained: starts over


class FakeHub:
    def __init__(self, fail=False):
        self.calls, self.closed, self.fail = [], False, fail

    def push_folder(self, step, folder, final=False, report_dir=None):
        if self.fail:
            raise RuntimeError("network")
        self.calls.append((step, Path(folder).name, final, Path(report_dir).name if report_dir else None,
                           sorted(p.name for p in Path(report_dir).iterdir()) if report_dir else []))

    def close(self):
        self.closed = True


from pathlib import Path  # noqa: E402


def test_the_recorder_writes_history_reports_the_adapter_state_and_pushes_each_save(tmp_path):
    from train.rl.cli import RewardTracker, RLCheckpointRecorder
    tracker, hub, saved = RewardTracker(), FakeHub(), []
    recorder = RLCheckpointRecorder(tmp_path / "out", prefix="rl", tracker=tracker, hub=hub,
                                    run_config={"lr": 5e-6, "hub_token": "no"}, lineage=lambda: [{"path": "sft.pt", "r": 16, "alpha": 32}],
                                    save_adapter=lambda path, step: saved.append((path.name, step)))
    checkpoint = tmp_path / "out" / "checkpoint-4"
    checkpoint.mkdir(parents=True)
    for step in range(1, 5):
        tracker(completions=[json.dumps(REF)], **_plain_rows(1))
        recorder.on_log(step, {"reward": 0.5 + 0.1 * step, "reward_std": 0.1, "kl": 0.01, "note": "text", "loss": 0.2})
    recorder.on_save(4, checkpoint)
    final = tmp_path / "out" / "final"
    final.mkdir()
    recorder.on_save(4, final, final=True)
    recorder.close()
    assert saved == [("adapter_state.pt", 4), ("adapter_state.pt", 4)]
    assert [(c[0], c[1], c[2], c[3]) for c in hub.calls] == [(4, "checkpoint-4", False, "rl_step_0000004"),
                                                              (4, "final", True, "rl_final_0000004")]
    assert {"metrics.json", "report.md", "reward.png", "reward_components.png", "hacking_watch.png"} <= set(hub.calls[0][4])
    report = json.loads((tmp_path / "out" / "reports" / "rl_step_0000004" / "metrics.json").read_text())
    assert report["kind"] == "rl" and report["lineage"][0]["path"] == "sft.pt" and "hub_token" not in report["run"]
    assert (tmp_path / "out" / "reports" / "index.md").exists() and hub.closed
    from train.evaluation.ckpt_report import load_history
    history = load_history(tmp_path / "out" / "metrics.jsonl")
    assert "train/reward" in history and "reward/content" in history and "train/note" not in history


def test_a_failing_upload_or_report_never_stops_the_run(tmp_path):
    from train.rl.cli import RLCheckpointRecorder
    checkpoint = tmp_path / "c"
    checkpoint.mkdir()
    for hub, reports in ((FakeHub(fail=True), True), (None, True)):
        recorder = RLCheckpointRecorder(tmp_path / "o", hub=hub, reports=reports,
                                        save_adapter=lambda path, step: (_ for _ in ()).throw(OSError("disk")))
        recorder.on_log(1, {"reward": 1.0})
        recorder.on_save(1, checkpoint)                      # must not raise
        recorder.close()


def test_the_trainer_callback_feeds_the_recorder_on_the_main_process_only(tmp_path):
    import types

    from train.rl.cli import make_trainer_callback

    class Spy:
        def __init__(self):
            self.logs, self.saves = [], []

        def on_log(self, step, logs):
            self.logs.append((step, logs))

        def on_save(self, step, folder, final=False):
            self.saves.append((step, Path(folder).name))
    spy = Spy()
    callback = make_trainer_callback(spy)
    args = types.SimpleNamespace(output_dir=str(tmp_path))
    main, other = types.SimpleNamespace(global_step=7, is_world_process_zero=True), types.SimpleNamespace(
        global_step=7, is_world_process_zero=False)
    callback.on_log(args, main, None, logs={"reward": 1.0})
    callback.on_save(args, main, None)
    callback.on_log(args, other, None, logs={"reward": 2.0})
    callback.on_save(args, other, None)
    assert spy.logs == [(7, {"reward": 1.0})] and spy.saves == [(7, "checkpoint-7")]


def test_load_wrapper_merges_the_earlier_adapter_and_attaches_a_new_lora(monkeypatch, tmp_path):
    import copy

    import torch

    from tests.test_continue_lora import Inner, X, _randomise_adapter, _wrapper
    from train.rl import cli as rl
    from train.training.model import DeepSeekOCR

    torch.manual_seed(0)
    base = Inner()
    sft = _wrapper(base)
    sft.add_lora(r=2, alpha=4, dropout=0.0, target_modules=["proj"])
    _randomise_adapter(sft)
    ckpt = tmp_path / "sft.pt"
    sft.save_checkpoint(ckpt, step=9, model_state=sft.trainable_state_dict())
    with torch.no_grad():
        expected = sft(X)
    monkeypatch.setattr(DeepSeekOCR, "from_pretrained", classmethod(lambda cls, *a, **k: cls(copy.deepcopy(base))))
    args = rl.parse_args(["train", "--data", "d", "--sft-checkpoint", str(ckpt), "--lora-r", "8", "--lora-alpha", "16",
                          "--lora-targets", ".*proj"])
    wrapper = rl.load_wrapper(args, torch.float32)
    with torch.no_grad():
        assert torch.allclose(wrapper(X), expected, atol=1e-5)          # starts exactly at the SFT model
    assert wrapper.lora_config_dict()["r"] == 8 and len(wrapper.lineage) == 1
    same = rl.parse_args(["train", "--data", "d", "--sft-checkpoint", str(ckpt), "--lora-r", "2", "--lora-alpha", "4",
                          "--lora-targets", ".*proj", "--lora-dropout", "0", "--same-adapter"])
    kept = rl.load_wrapper(same, torch.float32)
    with torch.no_grad():
        assert torch.allclose(kept(X), expected, atol=1e-5)
    assert kept.lineage == [] and kept.lora_config_dict()["r"] == 2


def test_the_rl_commands_default_to_per_save_folders_and_an_rl_prefix():
    from train.rl import cli as rl
    args = rl.parse_args(["train", "--data", "d"])
    assert args.state_prefix is None and args.reports is True and args.hub_every_save is True and args.same_adapter is False
    assert rl.parse_args(["check", "--data", "d", "--lora-r", "4"]).lora_r == 4


def test_epochs_replace_the_step_limit():
    from train.rl import cli as rl
    assert rl.trl_max_steps(rl.parse_args(["train", "--data", "d", "--max-steps", "30"])) == 30
    five = rl.parse_args(["train", "--data", "d", "--epochs", "5"])
    assert five.epochs == 5 and rl.trl_max_steps(five) == -1


def test_eligible_anchors_take_only_extracted_high_confidence_fields_with_their_printed_text():
    from train.rl.cli import eligible_anchors
    record = {"fields": [
        {"section": "s", "name": "date", "raw_value": "6/30/17", "normalized_value": "2017-06-30", "status": "extracted",
         "confidence": "high"},
        {"section": "s", "name": "maybe", "raw_value": "x", "status": "extracted", "confidence": "medium"},
        {"section": "s", "name": "missing", "raw_value": "", "status": "extracted", "confidence": "high"},
        {"section": "t", "name": "gone", "raw_value": "y", "status": "unreadable", "confidence": "high"}]}
    assert eligible_anchors(record) == {"s.date": "6/30/17"}


def test_only_the_eligible_fields_are_masked_and_the_guard_counters_are_kept(tmp_path):
    import collections
    stats = collections.Counter()
    rows = build_rich(tmp_path, [rich_item(i) for i in range(30)], stats=stats,
                      eligible=lambda item_id: {"name": "Ana Lopez", "city": "Springfield"})
    masked = {p for r in rows for p, s in json.loads(r["states"]).items() if s != "answerable"}
    assert masked and masked <= {"name", "city"}
    assert stats["examples"] == 30 and stats["masked"] > 0 and stats["localised"] > 0


def test_the_preview_page_shows_every_field_with_its_state(tmp_path):
    from train.rl.cli import write_preview
    rows = build_rich(tmp_path, [rich_item(i) for i in range(6)])
    write_rows(rows, tmp_path)
    (tmp_path / "build_stats.json").write_text(json.dumps({"examples": 6}))
    page = write_preview(tmp_path, tmp_path / "preview", n=3).read_text()
    assert page.count("class='ex'") == 3 and "answerable" in page
    assert "ana lopez" in page.lower() and '"examples": 6' in page


def test_build_leaves_out_the_excluded_languages(monkeypatch, tmp_path):
    from train.rl import cli as rl
    seen = {}

    class Dataset:
        records: list = []

        def __init__(self, *args, **kw):
            seen.update(kw)

        def __len__(self):
            return 0

    monkeypatch.setattr("train.examples.dataset.DocumentDataset", Dataset)
    rl.main(["build", "--root", "x", "--out", str(tmp_path), "--exclude-languages", "de"])
    assert seen["exclude_languages"] == ["de"]
    assert rl.parse_args(["build", "--root", "x", "--out", "y"]).exclude_languages is None


class _Answers:
    """Stands in for the generator: returns prepared answers and cut-off flags."""

    def __init__(self, answers, cut_off, fits=lambda *a: True):
        import types
        self.answers, self.flags = answers, cut_off
        self.transform = types.SimpleNamespace(fits=fits)

    def generate(self, model, items, budget=None):
        self.budget, self.cut_off = budget, self.flags[:len(items)]
        return self.answers[:len(items)]


def test_eval_scores_generated_answers_and_zeroes_cut_off_and_invalid_ones(tmp_path):
    from train.rl.cli import evaluate_rows
    from train.rl.checks import oracle_answer
    rows = build_rich(tmp_path, [rich_item(i) for i in range(3)])
    perfect = [oracle_answer(r) for r in rows]
    best = evaluate_rows(rows, tmp_path, _Answers(perfect, [False] * 3), None, 99, tmp_path / "best")
    assert best["examples"] == 3 and best["reward/valid_json"] == 1.0 and best["cut_off"] == 0
    evaluator = _Answers([perfect[0], perfect[1], "not json"], [False, True, False])
    worse = evaluate_rows(rows, tmp_path, evaluator, None, 99, tmp_path / "worse")
    assert evaluator.budget == 99 and worse["reward/valid_json"] == pytest.approx(1 / 3)
    assert worse["reward/total"] < best["reward/total"]
    lines = [json.loads(x) for x in (tmp_path / "worse" / "predictions.jsonl").read_text().splitlines()]
    assert [x["reward"] > 0 for x in lines] == [True, False, False] and lines[1]["prediction"] == perfect[1]
    assert json.loads((tmp_path / "worse" / "metrics.json").read_text()) == worse


def test_eval_counts_the_rows_that_are_too_long(tmp_path):
    from train.rl.cli import evaluate_rows
    from train.rl.checks import oracle_answer
    rows = build_rich(tmp_path, [rich_item(i) for i in range(2)])
    lengths = iter([False, True])
    evaluator = _Answers([oracle_answer(rows[1])], [False], fits=lambda *a: next(lengths))
    out = evaluate_rows(rows, tmp_path, evaluator, None, 10, tmp_path / "e")
    assert out["examples"] == 1 and out["skipped_too_long"] == 1


def test_the_eval_command_builds_the_model_from_the_sft_config_and_loads_the_checkpoint(monkeypatch, tmp_path):
    from train.rl import cli as rl
    from train.evaluation.gen_eval import GenerationEvaluator
    from train.training.model import DeepSeekOCR
    from train.rl.checks import oracle_answer
    rows = build_rich(tmp_path, [rich_item(i) for i in range(2)])
    write_rows(rows, tmp_path)
    seen = {}

    class Model:
        def load_adapter(self, checkpoint, **kw):
            seen.update(kw, checkpoint=checkpoint)

    answers = _Answers([oracle_answer(rows[0])], [False])
    monkeypatch.setattr(DeepSeekOCR, "from_pretrained", classmethod(lambda cls, *a, **k: Model()))
    monkeypatch.setattr("train.train.build_transform", lambda settings: answers.transform)
    monkeypatch.setattr(GenerationEvaluator, "generate",
                        lambda self, model, items, budget=None: (setattr(self, "cut_off", [False] * len(items)),
                                                                 answers.answers[:len(items)])[1])
    rl.main(["eval", "--data", str(tmp_path), "--checkpoint", "c.pt", "--config", "config/train_a100.yaml",
             "--out", str(tmp_path / "out"), "--max-examples", "1"])
    from train.training.config import load_config
    assert seen["checkpoint"] == "c.pt" and seen["r"] == load_config("train_a100")["lora_r"]
    assert json.loads((tmp_path / "out" / "metrics.json").read_text())["examples"] == 1


class _Draws:
    """Two documents, two draws each; both draws of a document share an id, as the real dataset's can."""
    records = [{"id": "doc:0"}, {"id": "doc:1"}]

    def __len__(self):
        return 4

    def __getitem__(self, index):
        return rich_item(index % 2)


def test_draws_that_share_an_id_keep_their_own_image(tmp_path):
    rows = build_rich(tmp_path, [rich_item(0), rich_item(0), rich_item(0)])
    assert len({r["id"] for r in rows}) == 1 and len({r["image"] for r in rows}) == 3


def test_a_dataset_build_reads_each_original_page_once_and_keeps_the_order(monkeypatch, tmp_path):
    from train.rl import cli as rl
    reads = []
    monkeypatch.setattr(rl, "rapidocr_lines", lambda image: reads.append(1) or RICH_LINES)
    monkeypatch.setattr(rl, "rapidocr_text", _reads)
    options = {"level": "strong", "p_degrade": 0.0, "seed": 3, "p_clean": 0.0}
    rows = rl.build_dataset_rows(_Draws(), tmp_path / "a", options)
    assert [r["image"][7:13] for r in rows] == ["000000", "000001", "000002", "000003"]
    assert len(reads) == 1                              # the two documents render the same page here
    plain = rl.build_rows([_Draws()[i] for i in range(4)], tmp_path / "b", lambda im: RICH_LINES, _reads,
                          eligible=lambda item_id: {}, **options)
    assert rows == plain


def test_a_page_without_a_masked_field_is_not_read_again(monkeypatch, tmp_path):
    monkeypatch.setattr("train.rl.data.PAGE_DAMAGE_P", 0.0)          # a damaged page is read again, on purpose

    def never(image):
        raise AssertionError("no OCR needed")

    rows = build_rows([rich_item(0)], tmp_path, lambda im: RICH_LINES, never, level="strong", p_degrade=1.0, p_clean=1.0)
    assert set(json.loads(rows[0]["states"]).values()) == {"answerable"}


def test_the_build_options_default_to_the_cpu_and_the_small_model():
    from train.rl import cli as rl
    args = rl.parse_args(["build", "--root", "x", "--out", "y"])
    assert (args.workers, args.ocr_model, args.ocr_device) == (None, "small", "cpu")
    assert rl.default_workers("cuda", 2) <= 4


def _vision_wrapper(monkeypatch, tmp_path, *flags):
    """load_wrapper on the toy model with a language-only SFT checkpoint behind it."""
    import copy

    import torch

    from tests.test_continue_lora import Inner, _randomise_adapter, _wrapper
    from train.rl import cli as rl
    from train.training.model import DeepSeekOCR

    torch.manual_seed(0)
    base = Inner()
    sft = _wrapper(base)
    sft.add_lora(r=2, alpha=4, dropout=0.0, target_modules=[r"proj"])
    _randomise_adapter(sft)
    ckpt = tmp_path / "sft.pt"
    sft.save_checkpoint(ckpt, step=9, model_state=sft.trainable_state_dict())
    monkeypatch.setattr(DeepSeekOCR, "from_pretrained", classmethod(lambda cls, *a, **k: cls(copy.deepcopy(base))))
    args = rl.parse_args(["train", "--data", "d", "--sft-checkpoint", str(ckpt), "--lora-r", "4", "--lora-alpha", "8",
                          *flags])
    return rl.load_wrapper(args, torch.float32), args


def test_train_vision_gives_the_vision_side_its_own_trainable_adapter(monkeypatch, tmp_path):
    import torch
    targets = r".*(language_model\.proj|multi_modal_projector)$"
    wrapper, args = _vision_wrapper(monkeypatch, tmp_path, "--lora-targets", targets, "--train-vision")
    assert args.train_vision and wrapper.vision_trained and wrapper.lang_trained
    trainable = {n for n, p in wrapper.named_parameters() if p.requires_grad}
    assert any("multi_modal_projector" in n and "lora_" in n for n in trainable)        # the vision adapter trains
    assert any("language_model" in n and "lora_" in n for n in trainable)
    assert all("lora_" in n or "view_separator" in n for n in trainable)                # never the base weights
    with torch.no_grad():                                                                # starts exactly at the SFT model
        assert all(p.abs().sum() == 0 for n, p in wrapper.named_parameters()
                   if "multi_modal_projector" in n and "lora_B" in n)


def test_without_train_vision_the_vision_side_stays_frozen(monkeypatch, tmp_path):
    wrapper, args = _vision_wrapper(monkeypatch, tmp_path, "--lora-targets", r".*language_model\.proj$")
    assert not args.train_vision and not wrapper.vision_trained
    assert not any(p.requires_grad for n, p in wrapper.named_parameters() if "multi_modal_projector" in n
                   or "vision_tower" in n or "view_separator" in n)


def test_train_vision_defaults_to_language_plus_vision_targets(monkeypatch, tmp_path):
    from train.training.model import VISION_LORA_TARGETS, DeepSeekOCR
    seen = []
    real = DeepSeekOCR.add_lora
    monkeypatch.setattr(DeepSeekOCR, "add_lora", lambda self, **kw: (seen.append(kw.get("target_modules")), real(self, **{**kw, "target_modules": ["proj"]}))[1])
    _vision_wrapper(monkeypatch, tmp_path, "--train-vision")
    assert seen[-1] == VISION_LORA_TARGETS                       # the stage's own adapter (the merged one used its own)


def test_the_vision_lora_regex_matches_the_vision_encoder_and_projector_but_not_the_sam_encoder():
    import re

    import torch
    from transformers import DeepseekOcr2Config
    from transformers.models.deepseek_ocr2.modeling_deepseek_ocr2 import DeepseekOcr2VisionModel

    from train.training.model import LORA_TARGETS, VISION_LORA_TARGETS
    with torch.device("meta"):
        tower = DeepseekOcr2VisionModel(DeepseekOcr2Config().vision_config)
    names = ["model.vision_tower." + n for n, m in tower.named_modules() if isinstance(m, torch.nn.Linear)]
    names += ["model.multi_modal_projector", "model.language_model.layers.0.self_attn.q_proj", "lm_head"]
    hit = [n for n in names if re.fullmatch(VISION_LORA_TARGETS, n)]
    assert not [n for n in names if re.fullmatch(LORA_TARGETS, n) and n not in hit]      # a superset of the language targets
    assert "model.multi_modal_projector" in hit and "model.language_model.layers.0.self_attn.q_proj" in hit
    assert not any("sam_encoder" in n for n in hit) and "lm_head" not in hit
    assert {n.split(".")[-1] for n in hit if "vision_encoder" in n} == {"q_proj", "k_proj", "v_proj", "o_proj",
                                                                        "gate_proj", "up_proj", "down_proj"}


class _Documents:
    """Four documents, two draws each, ordered as the real dataset orders them."""
    records = [{"id": f"doc:{i}"} for i in range(4)]

    def __len__(self):
        return 8

    def __getitem__(self, index):
        return rich_item(index % 4)


def test_a_sharded_build_gives_the_same_data_as_a_whole_one(monkeypatch, tmp_path):
    from train.rl import cli as rl
    monkeypatch.setattr(rl, "rapidocr_lines", lambda image: RICH_LINES)
    monkeypatch.setattr(rl, "rapidocr_text", _reads)
    options = {"level": "strong", "p_degrade": 0.8, "seed": 3, "p_clean": 0.1}
    whole_stats = collections.Counter()
    whole = rl.build_dataset_rows(_Documents(), tmp_path / "whole", options, stats=whole_stats)
    out = tmp_path / "parts"
    for shard in range(3):
        stats = collections.Counter()
        rows = rl.build_dataset_rows(_Documents(), out, options, stats=stats, shard=(shard, 3))
        rows_path, stats_path = rl.part_paths(out, shard)
        rl.write_rows(rows, out, rows_path)
        stats_path.write_text(json.dumps(stats))
    merged, stats = rl.merge_parts(out, 3)
    assert merged == whole == rl.load_rows(out) and stats == whole_stats
    assert all((out / r["image"]).read_bytes() == (tmp_path / "whole" / r["image"]).read_bytes() for r in merged)
    assert not list(out.glob("*.part-*"))


def test_merging_an_unfinished_build_fails_and_writes_no_data(tmp_path):
    from train.rl import cli as rl
    rows_path, stats_path = rl.part_paths(tmp_path, 0)
    rows_path.write_text("")
    stats_path.write_text("{}")
    with pytest.raises(FileNotFoundError, match="part-001"):
        rl.merge_parts(tmp_path, 2)
    assert not (tmp_path / "rl.jsonl").exists()


def test_the_shard_option_is_validated():
    from train.rl import cli as rl
    assert rl.parse_args(["build", "--root", "x", "--out", "y", "--shard", "2/8"]).shard == (2, 8)
    for bad in ("8/8", "1", "a/b"):
        with pytest.raises(SystemExit):
            rl.parse_args(["build", "--root", "x", "--out", "y", "--shard", bad])


def test_the_real_level_uses_the_sft_effects_adds_no_marks_and_reads_the_page_upright(tmp_path):
    from train.augment.degrade import MARKS
    from train.rl.data import build_example
    scenarios, turned = set(), 0
    for n in range(60):
        stats = collections.Counter()
        example = build_example(rich_item(0), random.Random(n), lambda im: RICH_LINES, _reads, level="real",
                                p_degrade=1.0, p_clean=1.0, stats=stats)
        info = example["degradation"][0]
        scenarios.add(info["scenario"])
        turned += 60 < info["angle"] < 300
        assert not {step[1] for step in info["effects"]} & set(MARKS) and example["page_damage"] is None
        assert example["upright"] == pytest.approx((360 - info["angle"]) % 360, abs=1e-3)
    assert {"phone", "scan", "fax", "messaging", "screen"} <= scenarios and turned


def test_a_field_the_real_effects_took_away_is_partial_not_answerable():
    from train.rl.data import build_example
    stats = collections.Counter()
    example = build_example(rich_item(0), random.Random(1), lambda im: RICH_LINES, lambda image: "", level="real",
                            p_degrade=1.0, p_clean=1.0, stats=stats)
    assert stats["effect_unread"] and "partial" in example["states"].values()
    assert "must_abstain" not in example["states"].values() and not example["damaged"]   # blind OCR proves nothing


@pytest.mark.parametrize("argv", [["build", "--root", "e", "--out", "o"], ["merge", "--out", "o", "--shards", "2"],
                                  ["check", "--data", "d"]])
def test_main_runs_the_command_it_parsed(monkeypatch, argv):
    from train.rl import cli as rl
    ran = []
    monkeypatch.setattr(rl, "setup_logging", lambda: None)
    monkeypatch.setattr(rl, f"cmd_{argv[0]}", lambda args: ran.append(args.command))
    rl.main(argv)
    assert ran == [argv[0]]


def test_the_rl_model_takes_float_pixels_when_its_weights_are_half_precision():
    import torch
    from train.rl import cli as rl

    model = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 2)).to(torch.bfloat16)
    pixels = torch.zeros((1, 3, 4, 4), dtype=torch.float32)
    with pytest.raises(RuntimeError):
        model(pixels)
    rl.accept_float_pixels(model)
    assert model(pixels).dtype == torch.bfloat16


def test_the_same_seed_gives_the_same_new_weights():
    import torch
    from train.training.seed import seed_everything

    def draw():
        seed_everything(3)
        return torch.nn.Linear(4, 4).weight.detach().clone()

    first = draw()
    torch.rand(5)                                   # anything drawn in between must not matter
    assert torch.equal(first, draw())
    seed_everything(4)
    assert not torch.equal(first, torch.nn.Linear(4, 4).weight)


def test_every_log_step_prints_the_reward_parts(tmp_path, caplog):
    from train.rl import cli as rl

    class Tracker:
        def drain(self):
            return {"reward/content": 0.5, "reward/damaged": 0.25, "calibration/ece": 0.1}

    recorder = rl.RLCheckpointRecorder(tmp_path, tracker=Tracker())
    with caplog.at_level("INFO"):
        recorder.on_log(3, {"reward": 0.4})
    recorder.close()
    assert "step 3 reward parts: content=0.500 damaged=0.250" in caplog.text and "ece" not in caplog.text
