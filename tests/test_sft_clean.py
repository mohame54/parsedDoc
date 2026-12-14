"""The SFT cleaning step: a record whose label would teach something wrong never reaches SFT; RL data is left alone."""
import json

import pytest

from train.examples.clean import clean_records, field_problems, main, page_support
from train.examples.dataset import DocumentDataset
from train.processors import DatasetProcessor
from tests.test_derive import _record

PROCESSOR = DatasetProcessor(preset="structured")


def garbled():
    record = _record()
    record["id"] = "d:bad"
    record["fields"][2].update(raw_value="AC\ufffdME", normalized_value="AC\ufffdME")   # the buyer, a string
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


# ---- fields whose label is unstable or misread, and answers that are not on the page ---------------------------

def with_total(value, language="en", **extra):
    record = _record()
    record.update(id="d:t", language=language, **extra)
    record["fields"][0].update(raw_value=value, normalized_value=value)
    return record


@pytest.mark.parametrize("text, kind", [("12 kg", "type_fallback"), ("ten", "type_fallback"),
                                        ("12345678901234567890", "type_fallback"), ("12,5", "number_misread"),
                                        ("1.234,50", "number_misread")])
def test_a_number_that_fell_back_to_text_or_was_misread_is_found(text, kind):
    assert [k for k, _ in field_problems(with_total(text)).values()] == [kind]


def test_a_well_formed_number_is_not_flagged_and_an_ambiguous_one_only_outside_english():
    assert field_problems(with_total("1,234.50")) == {} and field_problems(with_total("10")) == {}
    assert field_problems(with_total("12,345", language="en")) == {}
    assert [k for k, _ in field_problems(with_total("12,345", language="it")).values()] == ["number_ambiguous"]


def test_a_bad_field_is_taken_out_and_the_rest_of_the_record_is_kept():
    kept, dropped, report = clean_records([with_total("12 kg")], PROCESSOR)
    assert not dropped and [f["name"] for f in kept[0]["fields"]] == ["date", "buyer"]
    assert report["fields_removed"] == [{"kind": "type_fallback", "source": "d", "fields": 1}]
    assert "total" not in json.dumps([e["messages"][-1]["content"] for e in PROCESSOR.expand(kept[0], seed=0)
                                      if e["task"] == "extract_to_schema"])


def test_the_policies_drop_the_record_or_only_report():
    kept, dropped, _ = clean_records([with_total("12 kg")], PROCESSOR, fields="drop-record")
    assert dropped and not kept
    kept, dropped, report = clean_records([with_total("12 kg")], PROCESSOR, fields="warn")
    assert kept and kept[0]["fields"][0]["name"] == "total" and report["fields_flagged"]


def paged(page, *raws, **extra):
    """A record whose fields were transcribed as `raws`, with `page` as its page text."""
    record = _record()
    base = record["fields"][2]                                                    # a string field
    record.update(id="d:p", text=[page], fields=[dict(base, name=f"f{i}", raw_value=r, normalized_value=r)
                                                 for i, r in enumerate(raws)], **extra)
    return record


PAGE = "DRESSFORLESS Table36 400147433820ASSTBLK 24.99R SalesTax9.000% Total $141.67 第111/152页 thank you"


def test_values_glued_to_other_characters_are_on_the_page():
    assert page_support(paged(PAGE, "24.99", "36", "111", "152", "9.000", "141.67")) is None


def test_generated_text_in_the_answer_does_not_count_against_the_page():
    record = paged(PAGE, "DRESSFORLESS", "$141.67", "24.99R")
    record["figures"] = [{"type": "chart", "key_insight": "Sales rose steadily across every quarter shown",
                          "trend": "increasing"}]
    assert clean_records([record], PROCESSOR)[1] == []


def test_fields_transcribed_from_another_page_drop_the_record():
    record = paged(PAGE, "Bakery Rossi", "INV-2231", "18.40")
    kept, dropped, report = clean_records([record], PROCESSOR)
    assert dropped and not kept
    assert report["problems"] == [{"kind": "answer_not_on_page", "task": "-", "source": "d", "examples": 1}]
    assert clean_records([record], PROCESSOR, page_check=False)[1] == []


def test_an_impossible_date_removes_only_its_field():
    record = _record()
    record["fields"][1].update(status="extracted", raw_value="21321121", normalized_value="")
    assert [k for k, _ in field_problems(record).values()] == ["impossible_date"]
    kept, dropped, _ = clean_records([record], PROCESSOR)
    assert not dropped and [f["name"] for f in kept[0]["fields"]] == ["total", "buyer"]


@pytest.mark.parametrize("glyph, flagged", [("☒", False), ("□", False), ("√", False), ("( )", False),
                                            ("Ja □", True), ("☒ Nein", True), ("YES X NO", True), ("O", True)])
def test_a_bare_checkbox_glyph_is_a_boolean_and_a_compound_one_is_not_guessed(glyph, flagged):
    record = _record()
    record["fields"][2].update(data_type="boolean", raw_value=glyph, normalized_value=glyph)
    assert bool(field_problems(record)) is flagged


def with_field(name, value, data_type="string"):
    record = _record()
    record.update(id="d:f", language="en")
    record["fields"][2].update(name=name, raw_value=value, normalized_value=value, data_type=data_type)
    return record


@pytest.mark.parametrize("name, value, kind", [("cartons", '"', "no_content"), ("signature_mark", "-", "no_content"),
                                               ("adresse_electronique", "Colin", "wrong_kind"),
                                               ("email", "In den Ziegelwiesen 9", "wrong_kind"),
                                               ("autre_courriel", "non", "wrong_kind")])
def test_a_stray_mark_or_a_value_that_belongs_to_another_field_is_found(name, value, kind):
    assert [k for k, _ in field_problems(with_field(name, value)).values()] == [kind]


@pytest.mark.parametrize("name, value, data_type", [("quantity_1", "1", "number"), ("grade", "9", "string"),
                                                    ("email", "anna@example.org", "string"),
                                                    ("name", "Anna", "string"), ("tick", "\u2611", "boolean")])
def test_a_short_but_real_value_and_a_ticked_box_are_kept(name, value, data_type):
    assert field_problems(with_field(name, value, data_type)) == {}
