"""The SFT cleaning step: a record whose label would teach something wrong never reaches SFT; RL data is left alone."""
import json

import pytest

from train.examples.clean import clean_records, main
from train.examples.dataset import DocumentDataset
from train.processors import DatasetProcessor
from tests.test_derive import _record

PROCESSOR = DatasetProcessor(preset="structured")


def garbled():
    record = _record()
    record["id"] = "d:bad"
    record["fields"][0].update(raw_value="1�0", normalized_value="1�0")
    return record


def test_a_good_record_is_kept_and_a_garbled_one_is_dropped_with_its_tasks_named():
    kept, dropped, report = clean_records([_record(), garbled()], PROCESSOR)
    assert [r["id"] for r in kept] == ["d:1"] and [r["id"] for r in dropped] == ["d:bad"]
    assert {p["kind"] for p in report["problems"]} == {"garbled_text"}
    assert {p["task"] for p in report["problems"]} >= {"extract", "schema"}


def test_a_budget_drops_records_whose_answers_are_cut_in_training():
    count = lambda text: len(text.split())                                  # noqa: E731
    kept, dropped, _ = clean_records([_record()], PROCESSOR, count_tokens=count, max_answer_tokens=1)
    assert dropped and not kept


def test_the_command_writes_clean_files_and_fails_while_anything_is_dropped(tmp_path):
    (tmp_path / "train.jsonl").write_text(json.dumps(_record()) + "\n" + json.dumps(garbled()) + "\n")
    assert main([str(tmp_path), "--splits", "train"]) == 1
    assert [json.loads(l)["id"] for l in (tmp_path / "train.clean.jsonl").read_text().splitlines()] == ["d:1"]
    assert [json.loads(l)["id"] for l in (tmp_path / "train.dropped.jsonl").read_text().splitlines()] == ["d:bad"]
    (tmp_path / "train.jsonl").write_text(json.dumps(_record()) + "\n")
    assert main([str(tmp_path), "--splits", "train"]) == 0


def test_the_dataset_reads_the_clean_file_only_when_asked(tmp_path):
    (tmp_path / "train.jsonl").write_text(json.dumps(_record()) + "\n" + json.dumps(garbled()) + "\n")
    main([str(tmp_path), "--splits", "train"])
    raw = DocumentDataset(tmp_path, "train", PROCESSOR, load_images=False)
    clean = DocumentDataset(tmp_path, "train", PROCESSOR, load_images=False, clean=True)
    assert len(raw.records) == 2 and len(clean.records) == 1
    (tmp_path / "train.clean.jsonl").unlink()
    assert len(DocumentDataset(tmp_path, "train", PROCESSOR, load_images=False, clean=True).records) == 2   # warns
