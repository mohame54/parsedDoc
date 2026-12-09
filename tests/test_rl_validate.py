"""The data gate: a row that would teach or reward something wrong is dropped before training."""
import json

import pytest

from train.examples.answer_format import AnswerSpec, wrap_schema
from train.rl.data import best_label
from train.rl.validate import main, reference_problems, row_problems, validate, validity_checks

BASE = {"type": "object", "properties": {
    "invoice_no": {"type": ["string", "null"]}, "total": {"type": ["number", "null"]}, "date": {"type": ["string", "null"]},
    "items": {"type": "array", "items": {"type": "object", "properties": {
        "name": {"type": "string"}, "amount": {"type": "number"}}, "required": ["name", "amount"],
        "additionalProperties": False}}},
    "required": ["invoice_no", "total", "date", "items"], "additionalProperties": False}
REF = {"invoice_no": "INV-007", "total": 350.0, "date": "2024-03-01",
       "items": [{"name": "Service", "amount": 100.0}, {"name": "Parts", "amount": 250.0}]}
STATES = {"invoice_no": "answerable", "total": "must_abstain", "date": "partial"}
TAGS = {"total": "occluded", "date": "blurry"}
SPEC = AnswerSpec("val", "certainty", "percent", "why", "rotation")


def row(**over):
    r = {"id": "doc1", "reference": json.dumps(REF), "base_schema": json.dumps(BASE),
         "prompt_schema": json.dumps(wrap_schema(BASE, SPEC)), "spec": json.dumps(SPEC.to_dict()),
         "states": json.dumps(STATES), "tags": json.dumps(TAGS), "damaged": json.dumps(["total"]), "upright": 90.0,
         "label": best_label(REF, BASE, SPEC, STATES, TAGS, 90.0)}
    r.update(over)
    return r


def drops(r):
    return {p.kind for p in row_problems(r) if p.level == "drop"}


def test_a_correct_row_passes():
    assert row_problems(row()) == []


def test_the_label_teaches_null_on_unreadable_fields_and_unsure_on_hard_ones():
    label = json.loads(row()["label"])
    assert label["total"] == {"val": None, "certainty": 0, "why": "occluded"}
    assert label["date"] == {"val": "2024-03-01", "certainty": 60, "why": "blurry"}
    assert label["invoice_no"]["certainty"] == 100 and label["rotation"] == 90.0


def ref(**changes):
    return json.dumps({**REF, **changes})


@pytest.mark.parametrize("changes, kind", [
    ({"reference": ref(total=350)}, "reference_type"),
    ({"reference": json.dumps({k: v for k, v in REF.items() if k != "items"})}, "reference_breaks_schema"),
    ({"reference": ref(date="2094-03-01")}, "impossible_date"),
    ({"reference": ref(invoice_no="INV-0�7")}, "garbled_text"),
    ({"reference": ref(total=12345678901234567890.0)}, "number_too_long"),
    ({"reference": ref(total=None)}, "unreadable_without_value"),
    ({"states": json.dumps({**STATES, "subtotal": "partial"})}, "state_on_unknown_path"),
    ({"states": json.dumps({**STATES, "date": "hard"})}, "unknown_state"),
    ({"damaged": json.dumps(["subtotal"])}, "damaged_unknown_path"),
    ({"tags": json.dumps({**TAGS, "invoice_no": "blurry"})}, "tag_on_readable_field"),
    ({"tags": json.dumps({**TAGS, "date": "smudged"})}, "unknown_tag"),
    ({"upright": 360.0}, "bad_upright"),
    ({"prompt_schema": json.dumps(BASE)}, "prompt_schema_mismatch"),
    ({"base_schema": None, "prompt_schema": None}, "spec_without_schema"),
])
def test_a_wrong_row_is_dropped(changes, kind):
    assert kind in drops(row(**changes))


def test_the_old_label_with_a_sure_value_on_an_unreadable_field_is_dropped():
    old = json.loads(row()["label"])
    old["total"] = {"val": 350.0, "certainty": 100, "why": "occluded"}
    assert drops(row(label=json.dumps(old))) == {"label_not_reward_target"}


def test_a_wrapper_key_that_is_a_field_name_is_dropped():
    base = {"type": "object", "properties": {"why": {"type": ["string", "null"]}}}
    spec = AnswerSpec("val", "certainty", "unit", "why", None)
    r = {"id": "x", "reference": json.dumps({"why": "late"}), "base_schema": json.dumps(base),
         "prompt_schema": json.dumps(wrap_schema(base, spec)), "spec": json.dumps(spec.to_dict()), "upright": 0.0}
    assert "wrapper_key_clash" in drops(r)


def test_warnings_keep_the_row():
    reference = {**REF, "invoice_no": "N/A", "items": [{"name": "Service", "amount": 100.0}] * 2}
    problems = reference_problems(reference, BASE)
    assert {p.kind for p in problems} == {"null_written_as_text", "duplicate_record_id"}
    assert all(p.level == "warn" for p in problems)


def test_validate_splits_the_rows_and_the_check_fails_while_any_is_dropped():
    good, bad = row(), row(upright=400.0)
    kept, dropped, report = validate([good, bad])
    assert kept == [good] and dropped == [bad] and report["drop"] == {"bad_upright": 1}
    assert validity_checks([good])[0].status == "pass" and validity_checks([good, bad])[0].status == "fail"


def test_the_command_line_writes_the_clean_rows_and_fails_on_drops(tmp_path, capsys):
    rows = tmp_path / "rl.jsonl"
    rows.write_text(json.dumps(row()) + "\n" + json.dumps(row(upright=400.0)) + "\n")
    assert main([str(rows), "--out", str(tmp_path / "clean.jsonl"), "--report", str(tmp_path / "r.json")]) == 1
    assert len((tmp_path / "clean.jsonl").read_text().splitlines()) == 1
    assert json.loads((tmp_path / "r.json").read_text())["dropped"] == 1
    rows.write_text(json.dumps(row()) + "\n")
    assert main([str(rows)]) == 0
