"""SO-Bench as extract_to_schema data: ingest (validation, split by image, domain balance), the intent-as-prompt example,
the extended format on its schemas, the cleaner, and the dataset's `repeat`."""
import json
from pathlib import Path

import pytest
from PIL import Image

from corpus import sobench
from train.evaluation.scoring import schema_errors, schema_from_prompt
from train.examples.answer_format import unwrap_answer
from train.examples.clean import clean_records
from train.examples.dataset import DocumentDataset
from train.examples.derive import derive
from train.processors import DatasetProcessor

SCHEMA = {"type": "object", "properties": {"title": {"type": "string"}, "rows": {"type": "array", "items": {"$ref": "#/$defs/row"}}},
          "required": ["title", "rows"], "additionalProperties": False,
          "$defs": {"row": {"type": "object", "properties": {"n": {"anyOf": [{"type": "number"}, {"type": "null"}]}},
                            "required": ["n"], "additionalProperties": False}}}
ANSWER = {"title": "Sales {2019}", "rows": [{"n": 3}, {"n": None}]}
INTENT = 'Get the rows of the "{table}" chart'


def label(**over):
    base = {"image_url": "data/chartmuseum/images/a.png", "schema_json": SCHEMA, "structured_output": ANSWER,
            "user_intent": INTENT, "evaluation_labels": {"title": "exact"}}
    base.update(over)
    return base


def raw_dir(tmp_path, *names):
    for name in names:
        path = tmp_path / "raw" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (40, 30), "white").save(path)
    return tmp_path / "raw"


def record(tmp_path, **over):
    rec, why = sobench.convert("chartmuseum_a", label(**over), raw_dir(tmp_path, "data/chartmuseum/images/a.png"),
                               tmp_path / "out")
    assert why is None, why
    return rec


# ---- ingest ---------------------------------------------------------------------------------------------------

def test_a_valid_instance_becomes_a_record_with_its_image(tmp_path):
    rec = record(tmp_path)
    assert rec["id"] == "sobench:chartmuseum_a" and rec["fields"] == [] and rec["meta"]["category"] == "chart"
    assert rec["prebuilt"]["intent"] == INTENT and (tmp_path / "out" / rec["images"][0]).is_file()


@pytest.mark.parametrize("over, why", [
    ({"structured_output": {"title": 5, "rows": []}}, "answer_breaks_schema"),
    ({"schema_json": {"type": "objekt"}}, "schema_unreadable"),
    ({"user_intent": " "}, "unreadable_label"),
    ({"image_url": "data/chartmuseum/images/missing.png"}, "image_missing_or_unreadable"),
])
def test_a_bad_instance_is_left_out_with_its_reason(tmp_path, over, why):
    rec, got = sobench.convert("chartmuseum_a", label(**over), raw_dir(tmp_path, "data/chartmuseum/images/a.png"),
                               tmp_path / "out")
    assert rec is None and got == why


def test_an_instance_too_long_to_train_on_is_left_out(tmp_path):
    rec, got = sobench.convert("chartmuseum_a", label(), raw_dir(tmp_path, "data/chartmuseum/images/a.png"),
                               tmp_path / "out", max_chars=50)
    assert rec is None and got == "too_long"


def test_the_split_is_by_image_stable_and_near_the_share():
    urls = [f"data/hiertext/images/{i}.jpg" for i in range(4000)]
    val = [u for u in urls if sobench.split_of(u) == "val"]
    assert 0.15 < len(val) / len(urls) < 0.21
    assert all(sobench.split_of(u) == sobench.split_of(u) for u in urls[:50])


def test_domains_are_balanced_by_integer_repeats():
    assert sobench.domain_repeats({"chart": 440, "ui": 234, "document": 350, "natural_image": 413}) == \
        {"chart": 1, "ui": 2, "document": 1, "natural_image": 1}
    assert sobench.domain_repeats({"a": 1000, "b": 10})["b"] == sobench.MAX_REPEAT


def _many(tmp_path, n=40):
    labels = []
    names = []
    for i in range(n):
        dataset = ["rico", "chartmuseum", "docvqa", "hiertext"][i % 4]
        labels.append((f"{dataset}_{i}", label(image_url=f"data/{dataset}/images/{i}.jpg")))
        names.append(f"data/{dataset}/images/{i}.jpg")
    return labels, raw_dir(tmp_path, *names)


def test_build_appends_to_both_splits_balances_train_only_and_is_repeatable(tmp_path):
    labels, raw = _many(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    (out / "train.jsonl").write_text(json.dumps({"id": "own:1", "images": []}) + "\n")
    report = sobench.build(labels, raw, out)
    train = [json.loads(l) for l in (out / "train.jsonl").read_text().splitlines()]
    val = [json.loads(l) for l in (out / "val.jsonl").read_text().splitlines()]
    assert train[0]["id"] == "own:1" and all(r["id"].startswith("sobench:") for r in train[1:] + val)
    assert all("repeat" in r for r in train[1:]) and not any("repeat" in r for r in val)
    assert not {r["meta"]["image_url"] for r in train[1:]} & {r["meta"]["image_url"] for r in val}
    sobench.build(labels, raw, out)                                         # again: replaced, not doubled
    assert len((out / "train.jsonl").read_text().splitlines()) == len(train)
    assert report["labels"] == 40 and report["left_out"] == {}


def test_the_share_cap_keeps_sobench_below_it(tmp_path):
    labels, raw = _many(tmp_path, 80)
    out = tmp_path / "out"
    out.mkdir()
    (out / "train.jsonl").write_text("".join(json.dumps({"id": f"own:{i}", "images": []}) + "\n" for i in range(10)))
    sobench.build(labels, raw, out, max_share=0.5, balance=False)
    rows = [json.loads(l) for l in (out / "train.jsonl").read_text().splitlines()]
    assert sum(r["id"].startswith("sobench:") for r in rows) <= 10


def test_own_records_are_repeated_in_train_only_and_a_rerun_replaces_the_value(tmp_path):
    labels, raw = _many(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    for split in ("train", "val"):
        (out / f"{split}.jsonl").write_text(json.dumps({"id": f"own:{split}", "images": []}) + "\n")
    read = lambda split: [json.loads(l) for l in (out / f"{split}.jsonl").read_text().splitlines()]   # noqa: E731
    once = sobench.build(labels, raw, out)
    twice = sobench.build(labels, raw, out, own_repeat=2)
    assert read("train")[0]["repeat"] == 2 and "repeat" not in read("val")[0]
    assert twice["sobench_share_of_train_draws"] < once["sobench_share_of_train_draws"]
    sobench.build(labels, raw, out)
    assert "repeat" not in read("train")[0]


# ---- the example ----------------------------------------------------------------------------------------------

def test_the_intent_is_the_prompt_then_the_schema_and_the_answer_is_the_gold_json(tmp_path):
    rec = record(tmp_path)
    (example,) = derive(rec, __import__("random").Random(0))
    prompt = example["messages"][0]["content"][-1]["text"]
    assert example["task"] == "extract_to_schema" and prompt.startswith(INTENT)       # braces and quotes intact
    assert schema_from_prompt(prompt) == rec["prebuilt"]["schema"] and prompt.endswith("Return only the JSON object.")
    assert json.loads(example["messages"][-1]["content"]) == ANSWER and example["images"] == rec["images"]


def test_only_extract_to_schema_is_derived_from_such_a_record(tmp_path):
    rec = record(tmp_path)
    assert {e["task"] for e in DatasetProcessor(preset="visual").expand(rec)} == {"extract_to_schema"}
    assert derive(rec, __import__("random").Random(0), tasks=["ocr"]) == []


# ---- the extended format on these schemas ---------------------------------------------------------------------

@pytest.mark.parametrize("schema, answer", [
    (SCHEMA, ANSWER),
    ({"type": "array", "items": {"type": "string"}}, ["a", "b"]),                       # no `properties` at the root
    ({"type": ["object", "null"], "properties": {"a": {"type": "string"}}}, {"a": "x"}),  # nullable root
    ({"properties": {"a": {"type": "integer"}}}, {"a": 1}),                              # no `type`
])
def test_the_extended_format_wraps_valid_or_falls_back_to_plain(tmp_path, schema, answer):
    rec = record(tmp_path, schema_json=schema, structured_output=answer)
    dataset = DocumentDataset.__new__(DocumentDataset)                       # only what `_extend` reads
    dataset.extended_p, dataset.seed, dataset.augment, dataset.augment_p, dataset.fits = 1.0, 0, "off", 0.0, None
    dataset.processor = DatasetProcessor(preset="visual")
    wrapped = 0
    for index in range(30):                                                   # many spellings of the wrapper keys
        example = dataset._extend(dataset.processor.sample(rec, index=index), 0, index)
        shown = schema_from_prompt(example["messages"][0]["content"][-1]["text"])
        assert schema_errors(json.loads(example["messages"][-1]["content"]), shown) == 0   # it validates against its prompt
        wrapped += shown != schema
    if schema is SCHEMA:
        assert wrapped > 0                                                    # a normal schema is wrapped, not skipped


# ---- cleaner and dataset --------------------------------------------------------------------------------------

def test_the_cleaner_keeps_a_good_prebuilt_record_and_drops_one_whose_answer_breaks_its_schema(tmp_path):
    good, bad = record(tmp_path), record(tmp_path)
    bad = dict(bad, id="sobench:bad", prebuilt=dict(bad["prebuilt"], answer={"title": 1, "rows": []}))
    kept, dropped, report = clean_records([good, bad], DatasetProcessor(preset="visual"))
    assert [r["id"] for r in kept] == [good["id"]] and [r["id"] for r in dropped] == ["sobench:bad"]
    assert {p["kind"] for p in report["problems"]} >= {"reference_breaks_schema"}


def test_repeat_applies_to_training_only(tmp_path):
    rec = dict(record(tmp_path), repeat=3)
    (tmp_path / "out").mkdir(exist_ok=True)
    for split in ("train", "val"):
        (tmp_path / "out" / f"{split}.jsonl").write_text(json.dumps(rec) + "\n")
    p = DatasetProcessor(preset="visual")
    assert len(DocumentDataset(tmp_path / "out", "train", p, load_images=False).records) == 3
    assert len(DocumentDataset(tmp_path / "out", "val", p, load_images=False).records) == 1


def test_external_answers_may_use_an_integer_for_a_number_and_any_year(tmp_path):
    from train.rl.validate import sft_problems
    schema = {"type": "object", "properties": {"count": {"type": "number"}, "born": {"type": "string"}},
              "required": ["count", "born"], "additionalProperties": False}
    answer = {"count": 3, "born": "1889-06-09"}
    rec = record(tmp_path, schema_json=schema, structured_output=answer)
    kept, dropped, _ = clean_records([rec], DatasetProcessor(preset="visual"))
    assert kept and not dropped                                         # prebuilt: lenient
    (example,) = derive(rec, __import__("random").Random(0))
    assert {p.kind for p in sft_problems(example) if p.level == "drop"} == {"reference_type", "impossible_date"}


def test_a_rerun_reuses_the_images_it_already_wrote(tmp_path):
    raw = raw_dir(tmp_path, "data/chartmuseum/images/a.png")
    first, _ = sobench.convert("chartmuseum_a", label(), raw, tmp_path / "out")
    (raw / "data/chartmuseum/images/a.png").unlink()                     # the download is gone
    again, why = sobench.convert("chartmuseum_a", label(), raw, tmp_path / "out")
    assert why is None and again["images"] == first["images"]


# ---- references are written out when that is safe -------------------------------------------------------------

def test_local_references_are_written_out_so_every_leaf_can_carry_a_confidence(tmp_path):
    rec = record(tmp_path)
    shown = rec["prebuilt"]["schema"]
    assert "$ref" not in json.dumps(shown) and "$defs" not in shown and schema_errors(ANSWER, shown) == 0
    assert shown["properties"]["rows"]["items"]["properties"]["n"] == SCHEMA["$defs"]["row"]["properties"]["n"]


def test_a_cyclic_schema_keeps_its_references(tmp_path):
    cyclic = {"type": "object", "properties": {"child": {"$ref": "#/$defs/node"}}, "required": ["child"],
              "additionalProperties": False,
              "$defs": {"node": {"type": "object", "properties": {"next": {"$ref": "#/$defs/node"}},
                                 "additionalProperties": False}}}
    rec = record(tmp_path, schema_json=cyclic, structured_output={"child": {"next": {"next": {}}}})
    assert rec["prebuilt"]["schema"] == cyclic


def test_inlining_that_would_break_the_answer_or_blow_up_the_size_is_not_used():
    answer = {"a": 1}
    shrunk = {"type": "object", "properties": {"a": {"$ref": "#/$defs/x"}}, "additionalProperties": False,
              "$defs": {"x": {"type": "string"}}}              # the answer is already wrong here: stays as it was
    assert sobench.with_refs_inlined(shrunk, answer) == shrunk
    wide = {"type": "object", "properties": {f"p{i}": {"$ref": "#/$defs/big"} for i in range(30)},
            "$defs": {"big": {"type": "object", "properties": {f"k{i}": {"type": "string"} for i in range(30)}}}}
    assert sobench.with_refs_inlined(wide, {}) == wide          # 30 copies of a large definition: too much longer


# ---- the download ---------------------------------------------------------------------------------------------

def test_every_source_gets_an_absolute_folder_and_one_failing_source_does_not_stop_the_others(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "download.py").write_text(
        "import os\ncalls = []\n"
        "def process_a(out):\n    assert os.path.isabs(out)\n    open(os.path.join(out, 'a.txt'), 'w').write('x')\n"
        "def process_b(out):\n    raise RuntimeError('S3 is down')\n"
        "def process_c(out):\n    assert os.path.isabs(out)\n    open(os.path.join(out, 'c.txt'), 'w').write('x')\n")
    monkeypatch.chdir(tmp_path)                                              # a relative raw dir must still become absolute
    result = sobench.download(repo, Path("raw"), [("a", "process_a"), ("b", "process_b"), ("c", "process_c")])
    assert result["a"] == "ok" and result["c"] == "ok" and "S3 is down" in result["b"]
    assert (tmp_path / "raw" / "data" / "a.txt").is_file() and (tmp_path / "raw" / "data" / "c.txt").is_file()


def test_too_many_missing_images_stop_the_build_before_anything_is_written(tmp_path):
    labels, raw = _many(tmp_path, 8)
    for image in list(raw.rglob("*.jpg"))[:6]:                               # most downloads failed
        image.unlink()
    out = tmp_path / "out"
    out.mkdir()
    (out / "train.jsonl").write_text(json.dumps({"id": "own:1", "images": []}) + "\n")
    with pytest.raises(RuntimeError, match="no readable image"):
        sobench.build(labels, raw, out)
    assert (out / "train.jsonl").read_text() == json.dumps({"id": "own:1", "images": []}) + "\n"
    assert not (out / "val.jsonl").exists()


def test_an_image_one_folder_deeper_than_the_label_says_is_still_found(tmp_path):
    raw = raw_dir(tmp_path, "data/hiertext/images/test/abc123.jpg", "data/hiertext/images/test/sub/dup.jpg",
                  "data/hiertext/images/test/other/dup.jpg")
    assert sobench.locate(raw, "data/hiertext/images/abc123.jpg").name == "abc123.jpg"
    assert sobench.locate(raw, "data/hiertext/images/other/dup.jpg").parent.name == "other"   # same name twice: by trailing path
    rec, why = sobench.convert("hiertext_abc123", label(image_url="data/hiertext/images/abc123.jpg"), raw, tmp_path / "out")
    assert why is None and (tmp_path / "out" / rec["images"][0]).is_file()
    assert sobench.locate(raw, "data/hiertext/images/nope.jpg") == raw / "data/hiertext/images/nope.jpg"
