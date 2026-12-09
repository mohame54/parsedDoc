"""Each test pins one hole found in the RL reward review: before the fix, the reward paid for the wrong answer."""
import json
import random

import pytest

from train.evaluation.scoring import align, align_with
from train.examples.answer_format import AnswerSpec, sample_spec, schema_field_names, unwrap_answer, wrap_schema
from train.rl.reward import _auroc, aggregate, history_metrics, score_rl

UNIT = AnswerSpec("value", "confidence", "unit", None, None)


def W(value, confidence=1.0, **extra):
    return {"value": value, "confidence": confidence, **extra}


def run(answer, reference, spec=UNIT, schema=None, **kw):
    return score_rl(json.dumps(answer), json.dumps(reference), spec, prompt_schema=schema, **kw)


# ---- matching -----------------------------------------------------------------------------------------------

def test_confidences_follow_their_row_when_a_list_without_ids_is_reordered():
    reference = {"rows": [{"desc": "apple", "qty": 1}, {"desc": "pear", "qty": 2}]}
    answer = {"rows": [{"desc": W("pear"), "qty": W(2)}, {"desc": W("apple"), "qty": W(9, 0.0)}]}
    assert run(answer, reference)["parts"]["calibration"] == 1.0          # sure where right, unsure where wrong


def test_align_with_moves_parallel_trees_and_align_is_unchanged():
    reference = [{"desc": "apple"}, {"desc": "pear"}]
    predicted = [{"desc": "pear"}, {"desc": "apple"}]
    aligned, (conf,) = align_with(predicted, reference, [{"desc": 0.1}, {"desc": 0.9}])
    assert aligned == align(predicted, reference) == reference and conf == [{"desc": 0.9}, {"desc": 0.1}]


def test_invented_records_cost_something():
    reference = {"items": [{"name": "A", "v": 1}]}
    exact = run({"items": [{"name": W("A"), "v": W(1)}]}, reference)["total"]
    padded = run({"items": [{"name": W("A"), "v": W(1)}] + [{"name": W(f"X{i}"), "v": W(i)} for i in range(5)]},
                 reference)["total"]
    assert exact == 1.0 and padded < 0.5


def test_a_leaf_written_as_an_object_is_not_charged_twice():
    one = run({"a": {"value": {"x": 1}, "confidence": 1.0}, "b": W(2)}, {"a": 1, "b": 2})
    assert one["parts"]["content"] == pytest.approx((-0.5 + 1 + 2) / 2 / 2)   # a: missing (-0.5) only; b: right


# ---- what counts as correct ---------------------------------------------------------------------------------

def test_a_json_number_is_not_read_with_a_thousands_separator():
    assert run({"amt": W(12345.0)}, {"amt": 12.345})["stats"]["answerable"]["correct"] == 0
    assert run({"amt": W(12.345)}, {"amt": 12.345})["stats"]["answerable"]["correct"] == 1


@pytest.mark.parametrize("reference, value", [(2.0, 2), (2, 2.0), (100.0, 100), (5915, 5915.0)])
def test_an_integer_and_a_float_are_not_a_match(reference, value):
    for state, damaged in (("answerable", []), ("partial", []), ("answerable", ["x"]), ("must_abstain", [])):
        result = run({"x": W(value, 0.0)}, {"x": reference}, states={"x": state}, damaged=damaged)
        assert result["stats"][state]["correct"] == 0 and result["stats"][state]["wrong"] == 1
    result = run({"x": W(value)}, {"x": reference})
    assert result["parts"]["content"] == 0.0                                # -LAMBDA, the same as any wrong value


@pytest.mark.parametrize("answer, right", [("2017-05-06", True), ("May 6, 2017", True), ("6 May 2017", True),
                                           ("06/05/2017", False), ("05/06/2017", False), ("May 6", False)])
def test_a_date_must_mean_only_the_reference_date(answer, right):
    assert run({"d": W(answer)}, {"d": "2017-05-06"})["stats"]["answerable"]["correct"] == int(right)


def test_an_ambiguous_reference_date_accepts_either_reading():
    assert run({"d": W("2017-06-05")}, {"d": "05/06/2017"})["stats"]["answerable"]["correct"] == 1


def test_a_typo_in_a_long_text_is_a_near_miss_not_correct():
    text = ("Invoice for consulting services rendered during the third quarter of the fiscal year, payable within "
            "thirty days of receipt by bank transfer to the account given below")
    result = run({"t": W(text.replace("thirty", "thirtx"))}, {"t": text})
    assert result["stats"]["answerable"]["correct"] == 0 and result["parts"]["content"] < 0.7


def test_word_order_matters_except_in_name_fields():
    schema = {"type": "object", "properties": {"description": {"type": "string"}, "vendor_name": {"type": "string"}}}
    result = run({"description": "Stock Private Carlton", "vendor_name": "Smith John"},
                 {"description": "Carlton Private Stock", "vendor_name": "John Smith"}, spec=None, schema=schema)
    assert result["stats"]["answerable"]["correct"] == 1                  # the name only


def test_a_literal_word_is_strict_only_in_its_own_field():
    spec = AnswerSpec("value", "confidence", "level", "reason", None)
    plain = {"type": "object", "properties": {"note_text": {"type": ["string", "null"]},
                                              "grade": {"enum": ["low", "medium", "high"]}}}
    leaf = lambda v: {"value": v, "confidence": "high", "reason": "none"}       # noqa: E731
    reference = {"note_text": "high", "grade": "high"}
    free = run({"note_text": leaf("High"), "grade": leaf("high")}, reference, spec, wrap_schema(plain, spec))
    enum = run({"note_text": leaf("high"), "grade": leaf("High")}, reference, spec, wrap_schema(plain, spec))
    assert free["stats"]["answerable"]["correct"] == 2 and enum["stats"]["answerable"]["correct"] == 1


# ---- reading the answer -------------------------------------------------------------------------------------

def test_a_value_without_its_confidence_is_kept():
    spec = AnswerSpec("val", "confidence", "percent", None, None)
    schema = wrap_schema({"type": "object", "properties": {"n": {"type": ["number", "null"]}}}, spec)
    result = run({"n": {"val": 5915.0}}, {"n": 5915.0}, spec, schema)
    assert result["parts"]["content"] == 1.0 and result["parts"]["calibration"] == 0.0


def test_a_real_field_named_like_a_wrapper_key_is_not_unwrapped():
    plain = {"type": "object", "properties": {"value": {"type": "object", "properties": {
        "value": {"type": "number"}, "confidence": {"type": "string"}}}}}
    schema = wrap_schema(plain, UNIT)
    answer = {"value": {"value": W(1.0, 0.9), "confidence": W("x", 0.8)}}
    values, confidences, _, _ = unwrap_answer(answer, UNIT, strict=True, schema=schema)
    assert values == {"value": {"value": 1.0, "confidence": "x"}}
    assert confidences == {"value": {"value": 0.9, "confidence": 0.8}}


def test_sample_spec_avoids_field_names_and_keeps_old_draws_otherwise():
    plain = sample_spec(random.Random(1))
    assert sample_spec(random.Random(1), avoid={"price", "total"}) == plain
    names = schema_field_names({"type": "object", "properties": {"value": {}, "note": {}, "rotation": {}, "score": {}}})
    for seed in range(300):
        spec = sample_spec(random.Random(seed), p_extended=1.0, avoid=names)
        assert {spec.value_key, spec.confidence_key, spec.reason_key, spec.rotation_key}.isdisjoint(names)


# ---- other checks -------------------------------------------------------------------------------------------

def test_a_reference_that_does_not_parse_raises():
    with pytest.raises(ValueError):
        score_rl(json.dumps({"a": W(1)}), "{oops", UNIT)


def test_a_damaged_field_that_stayed_readable_is_still_expected_to_say_none():
    spec = AnswerSpec("value", "confidence", "unit", "reason", None)
    says_none = run({"a": W(1, reason="none")}, {"a": 1}, spec, damaged=["a"])
    says_blurry = run({"a": W(1, reason="blurry")}, {"a": 1}, spec, damaged=["a"])
    assert says_none["parts"]["reason"] == 1.0 and says_blurry["parts"]["reason"] == 0.0


def test_ece_of_a_calibrated_model_on_the_level_scale_is_zero():
    rows = [{"total": 1, "valid": True, "stats": {}, "confidence_rows": [(c, int(i < c * 10))]}
            for c in (0.2, 0.5, 0.9) for i in range(10)]
    assert aggregate(rows)["ece"] == 0.0


def test_auroc_matches_the_pairwise_definition():
    rng = random.Random(0)
    pairs = [(rng.choice([0.2, 0.5, 0.9, rng.random()]), rng.randint(0, 1)) for _ in range(200)]
    pos, neg = [s for s, c in pairs if c], [s for s, c in pairs if not c]
    brute = sum(1.0 if p > q else 0.5 if p == q else 0.0 for p in pos for q in neg) / (len(pos) * len(neg))
    assert _auroc(pairs) == round(brute, 4)


def test_new_metrics_abstain_over_valued_fields_and_unreadable_schemas():
    plain = {"type": "object", "properties": {"a": {"type": ["number", "null"]}, "b": {"type": ["number", "null"]}}}
    rows = [run({"a": None, "b": 1.0}, {"a": None, "b": 2.0}, None, {"type": "objekt"}),
            run({"a": None, "b": None}, {"a": None, "b": 2.0}, None, plain)]
    out = history_metrics(rows)
    assert out["behaviour/abstain_rate_answerable"] == 0.75                # counts the empty field `a` too
    assert out["behaviour/abstain_rate_valued_answerable"] == 0.5          # only `b`, which has a value
    assert out["schema/unreadable_rate"] == 0.5 and rows[0]["parts"]["schema"] == 1.0


# ---- round 3: values that look alike but are not the same ---------------------------------------------------

def _correct(answer, reference, key="x"):
    return run({key: answer}, {key: reference}, spec=None)["stats"]["answerable"]["correct"] == 1


@pytest.mark.parametrize("answer, reference", [
    ("5551234569", "5551234567"), ("12345678901234567891", "12345678901234567890"),
    ("1234567890999999", "1234567890123456"), (1000000001.0, 1000000000.0)])
def test_numbers_are_compared_exactly_with_every_digit(answer, reference):
    assert not _correct(answer, reference)


@pytest.mark.parametrize("answer, reference", [
    ("7", "007"), ("2139", "02139"), ("O-", "O+"), ("5°C", "-5°C"), ("125 kg", "12.5 kg"), ("12", "1/2"),
    ("2/1", "1/2"), ("1-3", "3-1"), ("123", "1.2.3"), ("€100", "$100"), ("yes", "1")])
def test_text_that_only_looks_the_same_is_a_near_miss(answer, reference):
    result = run({"x": answer}, {"x": reference}, spec=None)
    assert result["stats"]["answerable"]["correct"] == 0 and 0.5 < result["parts"]["content"] < 1.0


@pytest.mark.parametrize("answer, reference", [
    ("$1,234.50", "1234.50"), ("1.234,50 EUR", "€1,234.50"), ("USD 100", "$100"), ("S (238969)", "S(238969)"),
    ("A-1", "A1"), ("tea house.", "Tea House"), ("June 30, 2017", "2017-06-30"), ("5/6/2017", "05/06/2017"),
    ("7:30pm", "19:30"), ("19.30 Uhr", "19:30"), ("Yes", "true"), ("(12)", "-12"), ("15%", "15"), (".5", "0.5"),
    ("12,5 kg", "12.5 kg"), ("7,569,000.00", "7569000"), ("€ 99,90", "99.90 EUR"), ("¥500", "JPY 500")])
def test_the_same_value_written_another_way_is_still_correct(answer, reference):
    assert _correct(answer, reference)


def test_every_record_is_scored_when_records_share_an_id():
    reference = {"items": [{"name": "Service", "amount": 100.0}, {"name": "Service", "amount": 250.0}]}
    only_last = run({"items": [{"name": "Service", "amount": 250.0}]}, reference, spec=None)
    both = run(reference, reference, spec=None)
    assert only_last["parts"]["content"] < both["parts"]["content"] == 1.0


def test_a_misread_record_id_is_charged_once_and_surplus_records_are_charged():
    reference = {"items": [{"name": "Widget", "price": 1.0}]}
    misread = run({"items": [{"name": "Widgit", "price": 1.0}]}, reference, spec=None)
    assert misread["parts"]["content"] == pytest.approx((-0.5 + 1) / 2)       # the reference record is missing, once
    surplus = run({"items": [{"name": "Widget", "price": 1.0}, {"name": "Gadget", "price": 2.0}]}, reference, spec=None)
    assert surplus["stats"]["answerable"]["wrong"] == 2                         # the invented record's two values


def test_reasons_follow_duplicate_records():
    from train.examples.answer_format import wrap_answer
    spec = AnswerSpec("value", "confidence", "unit", "reason", None)
    schema = {"type": "object", "properties": {"items": {"type": "array", "items": {"type": "object", "properties": {
        "name": {"type": "string"}, "amount": {"type": "number"}}}}}}
    reference = {"items": [{"name": "Service", "amount": 100.0}, {"name": "Service", "amount": 250.0}]}
    label = json.loads(wrap_answer(reference, schema, spec, reasons={"items[name=service#2].amount": "blurry"}))
    assert label["items"][0]["amount"]["reason"] == "none" and label["items"][1]["amount"]["reason"] == "blurry"


# ---- round 3: the data builder ------------------------------------------------------------------------------

def test_a_hidden_value_is_not_readable_inside_a_longer_word():
    from train.rl.data import still_readable
    page = "Invoice 12500 Date 2024-03-01 Subtotal Tax 125.00 Total 12,625.00"
    assert not still_readable("2500", [page]) and not still_readable("Acme", ["Supplier Acmetech Ltd"])
    assert still_readable("2,500.00", ["Subtotal 2,500. 00 Tax"]) and still_readable("Invoice", ["lnvoice 12500"])


def test_a_whole_number_float_is_searched_as_printed():
    from train.rl.data import localise, printed
    assert printed(5915.0) == "5915" and printed(12.5) == "12.5"
    assert localise({"n": printed(5915.0)}, [{"text": "Page 5915", "box_px": [0, 0, 1, 1]}])
