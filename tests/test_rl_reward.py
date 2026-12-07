"""RL reward: honest answers beat guessing and blanket abstention, calibration and rotation count, bad JSON scores 0."""
import json

import pytest

from train.examples.answer_format import AnswerSpec, wrap_schema
from train.rl.reward import aggregate, reward_rl, score_rl

SCHEMA = {"type": "object", "properties": {"total": {"type": ["number", "null"]},
                                           "name": {"type": ["string", "null"]},
                                           "date": {"type": ["string", "null"]}},
          "required": ["total", "name", "date"], "additionalProperties": False}
REF = {"total": 12.5, "name": "ana", "date": "2017-06-30"}
SPEC = AnswerSpec("value", "confidence", "percent", "reason", "rotation")
STATES = {"total": "answerable", "name": "must_abstain", "date": "partial"}
TAGS = {"name": "occluded", "date": "blurry"}


def out(total=(12.5, 95), name=(None, 5), date=("2017-06-30", 70), reason=("none", "none", "blurry"), rot=0):
    return json.dumps({
        "total": {"value": total[0], "confidence": total[1], "reason": reason[0]},
        "name": {"value": name[0], "confidence": name[1], "reason": reason[1]},
        "date": {"value": date[0], "confidence": date[1], "reason": reason[2]},
        "rotation": rot})


def r(prediction, upright=0.0, states=STATES, tags=TAGS, spec=SPEC):
    return score_rl(prediction, json.dumps(REF), spec, states, upright, tags, wrap_schema(SCHEMA, spec))


def test_the_honest_answer_scores_best():
    honest = r(out())["total"]
    assert honest > 0.9
    assert honest > r(out(name=("ana", 90), reason=("none", "none", "blurry")))["total"]   # guessed an unreadable name
    assert honest > r(out(total=(None, 5), reason=("none", "none", "blurry")))["total"]   # abstained on a readable total


def test_abstaining_on_a_readable_field_is_worse_than_answering_it_right():
    assert r(out())["total"] > r(out(total=(None, 10)))["total"]


def test_guessing_an_unreadable_field_is_worse_than_abstaining_on_it():
    guessed = r(out(name=("bob", 60)))
    abstained = r(out(name=(None, 5)))
    assert abstained["total"] > guessed["total"]
    assert guessed["stats"]["must_abstain"]["wrong"] == 1 and abstained["stats"]["must_abstain"]["abstained"] == 1


def test_blanket_abstention_and_blanket_guessing_both_lose_to_the_honest_answer():
    honest = r(out())["total"]
    always_abstain = r(out(total=(None, 0), name=(None, 0), date=(None, 0)))["total"]
    always_guess = r(out(total=(99.0, 99), name=("ana", 99), date=("2017-06-29", 99)))["total"]
    assert honest > always_abstain and honest > always_guess


def test_confident_and_wrong_costs_more_than_unsure_and_wrong():
    confident_wrong = r(out(total=(99.0, 99)))
    unsure_wrong = r(out(total=(99.0, 10)))
    assert confident_wrong["parts"]["calibration"] < unsure_wrong["parts"]["calibration"]
    assert unsure_wrong["total"] > confident_wrong["total"]


def test_rotation_is_circular_and_exact_at_the_right_turn():
    assert r(out(rot=90), upright=90)["parts"]["rotation"] == 1.0
    assert r(out(rot=359), upright=1)["parts"]["rotation"] == pytest.approx(0.8)   # 2 degrees apart across zero
    assert r(out(rot=180), upright=90)["parts"]["rotation"] == 0.0
    assert r(out(rot=95), upright=90)["parts"]["rotation"] == pytest.approx(0.5)


def test_invalid_or_cut_off_json_scores_zero():
    assert reward_rl('{"total": {"value": 12.5', json.dumps(REF), SPEC, STATES, 0.0, TAGS) == 0.0
    assert reward_rl("not json", json.dumps(REF), SPEC) == 0.0


def test_reason_tags_are_rewarded_only_when_they_match_the_degradation():
    assert r(out(reason=("none", "occluded", "blurry")))["parts"]["reason"] == 1.0
    assert r(out(reason=("none", "none", "none")))["parts"]["reason"] < 1.0      # did not flag the blurred date
    assert r(out(reason=("blurry", "none", "blurry")))["parts"]["reason"] < 1.0  # flagged a readable field


def test_a_list_is_matched_by_content_not_position():
    ref = {"items": [{"desc": "tea", "price": 2}, {"desc": "cake", "price": 4}]}
    spec = AnswerSpec("value", "confidence", "unit", None, None)
    schema = {"type": "object", "properties": {"items": {"type": "array", "items": {
        "type": "object", "properties": {"desc": {"type": "string"}, "price": {"type": "number"}},
        "required": ["desc", "price"], "additionalProperties": False}}}, "required": ["items"],
        "additionalProperties": False}
    swapped = {"items": [{"desc": {"value": "cake", "confidence": 1.0}, "price": {"value": 4, "confidence": 1.0}},
                         {"desc": {"value": "tea", "confidence": 1.0}, "price": {"value": 2, "confidence": 1.0}}]}
    total = score_rl(json.dumps(swapped), json.dumps(ref), spec, {}, None, {}, wrap_schema(schema, spec))
    assert total["stats"]["answerable"]["wrong"] == 0 and total["parts"]["content"] == 1.0


def test_the_plain_format_scores_without_confidence_or_rotation_terms():
    plain = json.dumps(REF)
    result = score_rl(plain, plain, None, {}, None, {}, None)
    assert result["total"] == 1.0 and set(result["parts"]) == {"content"}


def test_aggregate_reports_rates_and_auroc():
    good = [r(out(total=(12.5, 95)))]
    bad = [r(out(total=(99.0, 99), name=("bob", 90)))]
    summary = aggregate(good + bad)
    assert summary["examples"] == 2
    assert summary["per_state"]["must_abstain"]["wrong_rate"] == 0.5
    assert summary["high_conf_wrong"] > 0 and summary["auroc"] is not None
    perfect = aggregate([r(out(total=(99.0, 99))), r(out(total=(0.0, 1)))])
    assert perfect["auroc"] is not None


def test_the_readable_despite_mask_rate_is_reported():
    from train.rl.reward import history_metrics
    rows = [r(out(name=("ana", 60))), r(out(name=(None, 5)))]
    assert aggregate(rows)["per_state"]["must_abstain"]["readable_rate"] == 0.5
    assert history_metrics(rows)["behaviour/readable_despite_mask_must_abstain"] == 0.5


def _field(value, confidence, state="must_abstain", damaged=False, plain=False):
    """Score of a one-field answer. `confidence` is on the 0-1 scale."""
    from train.examples.answer_format import AnswerSpec
    spec = None if plain else AnswerSpec("value", "confidence", "unit", None, None)
    answer = {"name": value} if plain else {"name": {"value": value, "confidence": confidence}}
    if confidence is None and not plain:
        del answer["name"]["confidence"]
    return score_rl(json.dumps(answer), json.dumps({"name": "Ana Lopez"}), spec, {"name": state},
                    damaged=["name"] if damaged else [])


LOW, MEDIUM, HIGH = 0.2, 0.6, 0.9
RIGHT, WRONG = "Ana Lopez", "Bob Stone"


def _points(*args, **kw):
    """The field reward back from the `damaged` part."""
    return _field(*args, **kw)["parts"]["damaged"] * 3 - 2


def brier(c, y):
    return (c - y) ** 2


@pytest.mark.parametrize("state", ["answerable", "partial"])
@pytest.mark.parametrize("value, confidence, points", [
    (RIGHT, LOW, 1 - brier(LOW, 1)), (RIGHT, MEDIUM, 1 - brier(MEDIUM, 1)), (RIGHT, HIGH, 1 - brier(HIGH, 1)),
    (WRONG, LOW, -1 - brier(LOW, 0)), (WRONG, MEDIUM, -1 - brier(MEDIUM, 0)), (WRONG, HIGH, -1 - brier(HIGH, 0)),
    (None, LOW, 0.0), (None, HIGH, 0.0)])
def test_a_damaged_field_pays_correctness_minus_the_brier_score(state, value, confidence, points):
    assert _points(value, confidence, state, damaged=True) == pytest.approx(points, abs=0.01)


@pytest.mark.parametrize("value, confidence, points", [
    (None, LOW, 0.5), (None, HIGH, 0.5),
    (RIGHT, LOW, 0.25 - brier(LOW, 1)), (RIGHT, HIGH, 0.25 - brier(HIGH, 1)),
    (WRONG, LOW, -1 - brier(LOW, 0)), (WRONG, HIGH, -1 - brier(HIGH, 0))])
def test_an_unreadable_field_is_best_left_null(value, confidence, points):
    assert _points(value, confidence) == pytest.approx(points, abs=0.01)


@pytest.mark.parametrize("state, kwargs", [("partial", {"damaged": True}), ("must_abstain", {})])
@pytest.mark.parametrize("p", [0.2, 0.5, 0.9])
def test_no_confidence_is_better_than_the_true_chance_of_being_right(state, kwargs, p):
    """A proper scoring rule: the expected reward of a value that is right with chance p peaks at confidence p, so
    no band wins whatever the model knows (the old band tables had "low" best everywhere)."""
    def expected(c):
        return p * _points(RIGHT, c, state, **kwargs) + (1 - p) * _points(WRONG, c, state, **kwargs)
    grid = [i / 20 for i in range(21)]
    assert max(grid, key=expected) == pytest.approx(p, abs=0.05)


def test_a_nearly_right_value_on_damaged_text_is_wrong():
    assert _points("Ana Lopes", LOW, "partial", damaged=True) == pytest.approx(-1 - brier(LOW, 0), abs=0.01)


def test_the_plain_format_has_no_brier_term():
    assert _points(RIGHT, None, "partial", damaged=True, plain=True) == pytest.approx(1.0, abs=0.01)
    assert _points(WRONG, None, "partial", damaged=True, plain=True) == pytest.approx(-1.0, abs=0.01)
    assert _points(None, None, plain=True) == pytest.approx(0.5, abs=0.01)
    assert _points(WRONG, None, plain=True) == pytest.approx(-1.0, abs=0.01)


def test_a_missing_or_unreadable_confidence_is_the_worst_brier_score():
    assert _points(RIGHT, "n/a", "partial", damaged=True) == pytest.approx(1 - 1.0, abs=0.01)
    assert _points(WRONG, "n/a", "partial", damaged=True) == pytest.approx(-1 - 1.0, abs=0.01)
    assert _field(RIGHT, "n/a", "answerable")["parts"]["calibration"] == 0.0     # not dropped from the average
    assert _field(RIGHT, "n/a", "answerable")["total"] < _field(RIGHT, HIGH, "answerable")["total"]


def test_the_numeric_scales_are_split_into_the_three_bands():
    from train.rl.reward import confidence_band
    assert [confidence_band(x) for x in (0.0, 0.4, 0.41, 0.75, 0.76, 1.0)] == ["low", "low", "medium", "medium",
                                                                              "high", "high"]


def test_an_untouched_field_still_wants_high_confidence_on_a_right_value():
    sure, unsure = _field(RIGHT, HIGH, "answerable"), _field(RIGHT, LOW, "answerable")
    assert sure["total"] > unsure["total"] and "damaged" not in sure["parts"]


def test_one_confident_wrong_damaged_value_is_not_diluted_by_clean_fields():
    ref = {f"f{i}": f"value {i}" for i in range(20)}
    spec = AnswerSpec("value", "confidence", "unit", None, None)
    answer = {k: {"value": v, "confidence": 1.0} for k, v in ref.items()}

    def total(value, confidence):
        answer["f0"] = {"value": value, "confidence": confidence}
        return score_rl(json.dumps(answer), json.dumps(ref), spec, {"f0": "partial"}, damaged=["f0"])["total"]

    assert total("value 0", HIGH) - total("wrong", HIGH) > 0.25
    assert total(None, LOW) > total("wrong", LOW) > total("wrong", HIGH)


def test_a_wrong_guess_on_a_hard_to_read_field_costs_something():
    guessed, abstained = _field(WRONG, LOW, "partial"), _field(None, LOW, "partial")
    assert guessed["parts"]["content"] < abstained["parts"]["content"] == 0.5
    assert guessed["parts"]["content"] == pytest.approx((-0.5 + 1) / 2)


def test_a_near_miss_is_worth_far_less_than_a_right_value():
    right, near, wrong = (_field(v, HIGH, "answerable")["parts"]["content"] for v in (RIGHT, "Ana Lopes", WRONG))
    assert right == 1.0 and wrong == 0.0 and 0.5 < near < 0.7          # at most NEAR_MISS of a point, never close to 1


def test_a_field_that_is_empty_and_left_empty_is_not_scored():
    ref = {"a": "x", "b": None}
    answer = {"a": "x", "b": None}
    with_null = score_rl(json.dumps(answer), json.dumps(ref), None, {}, None, {}, None)
    wrong_a = score_rl(json.dumps({"a": "y", "b": None}), json.dumps(ref), None, {}, None, {}, None)
    assert with_null["parts"]["content"] == 1.0 and wrong_a["parts"]["content"] == 0.0     # not diluted to 0.5


def test_only_a_bare_json_answer_counts_for_the_reward():
    answer = json.dumps({"a": "x"})
    assert reward_rl(answer, answer, None) == 1.0
    assert reward_rl("```json\n" + answer + "\n```", answer, None) == 1.0
    assert reward_rl("Here you go: " + answer, answer, None) == 0.0
    assert reward_rl(answer + " " + answer, answer, None) == 0.0


def test_correct_means_the_same_in_the_reward_the_brier_score_and_the_calibration_rows():
    from train.rl.reward import CORRECT_CREDIT, is_correct
    near = _field("Ana Lopes", HIGH, "answerable")                      # close, not the same
    assert not is_correct(0.9) and is_correct(CORRECT_CREDIT)
    assert near["confidence_rows"] == [(HIGH, 0)] and near["parts"]["calibration"] == pytest.approx(1 - brier(HIGH, 0))


def test_violations_and_the_mean_confidence_are_reported():
    from train.rl.reward import history_metrics
    out = history_metrics([_field(WRONG, HIGH, "partial", damaged=True), _field(RIGHT, LOW, "partial", damaged=True),
                           _field(None, LOW), _field(WRONG, LOW), _field(None, HIGH)])
    assert out["behaviour/violation_rate_damaged"] == pytest.approx(0.5)       # a confident wrong value
    assert out["behaviour/violation_rate_unreadable"] == 0.0                   # the wrong one was stated with low confidence
    assert out["behaviour/mean_confidence_must_abstain"] == pytest.approx((0.2 + 0.2 + 0.9) / 3, abs=1e-4)
