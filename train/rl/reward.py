"""Reward for the RL answers (extended format, see train/examples/answer_format.py). Plain SFT scoring is in train/evaluation/gen_eval.py and
is not changed by this module.

Every reference field has a state, set when the example was built (train/rl/data.py):
  answerable   the field is readable.
  partial      the field is hard to read.
  must_abstain the field is unreadable on this page.
and some fields are also marked `damaged`: blurred, re-compressed or covered, but not proven unreadable.

How a field is scored depends on what happened to it. Confidence is read on a 0..1 scale (low / medium / high are
only the 0.2 / 0.5 / 0.9 of the `level` scale, and the bands used for the violation metrics).

  One definition of "correct": the same value (full credit, CORRECT_CREDIT = 1.0). It is used by every reward, by the
  Brier score, the exact accuracy and the calibration metrics. A near miss is not correct, however long the text: a
  one-character slip in a long string can reach 0.99 similarity, so a threshold below 1 would pay it as right.

  untouched (answerable): correct +1, a near miss at most +NEAR_MISS, null -BLANK, wrong -LAMBDA. A field that is
                 null in the reference and left null is not scored.
  untouched but hard to read (partial, not marked damaged): the same, but null costs -PARTIAL_BLANK and wrong
                 -PARTIAL_WRONG.
  damaged (blurred, re-compressed or covered, but not proven unreadable): correct +1, null -BLANK, wrong -LAMBDA, minus
                 BRIER_W * (confidence - was_right)^2 on every value that was given.
  must_abstain: null +0.5, correct +0.25, wrong -LAMBDA, minus the same Brier term on every value that was given. Even a
                 right guess never beats abstaining, whatever the confidence: the page says the field cannot be read.

  The Brier term is a proper scoring rule (RLCR, Damani et al. 2025): the expected reward is highest when the stated
  confidence equals the real chance of being right, so no band is better than another whatever the model knows. A
  confidence that is missing or cannot be read costs the worst Brier score (1.0). The plain format states no
  confidence, so it has no Brier term: its tables are the same without it.

  The answer must have the reference's form, not only its meaning: a number written as text ("2.1" for 2.1), a
  boolean as a word, or a Literal word in another case or with other characters ("HIGH" for "high") keeps only
  TYPE_FACTOR of its credit, so it is never correct: it earns at most a near miss and counts as wrong for the Brier
  score and the exact accuracy. An integer where the reference has a float (2 for 2.0) or the other way round is not
  a match at all: it earns nothing and is scored as a wrong value. A confidence or a rotation of the wrong form is
  read as missing.

  A null on a field that can be read costs something. When it was free, a model that was right less than half the time
  gained by leaving fields empty, and the reward rose while exact accuracy fell.

Components, each in [0, 1], averaged with weights (a component that does not apply is left out and the rest are
renormalised):
  content      the untouched fields, mean reward clipped to [-1, 1] and mapped to [0, 1]
  damaged      the damaged and must_abstain fields, mean reward mapped from [-2, 1] to [0, 1]. Kept apart so that one
               confident wrong value is not diluted by the many clean fields of the page
  calibration  the untouched fields that have a value in the reference or in the answer: 1 - mean Brier score of the
               stated confidence against being right (a missing confidence scores 1.0, so leaving it out cannot raise the
               reward). A field left null counts as BLANK_BRIER, so a wrong value cannot be dropped from the average by
               not giving it. The damaged and unreadable fields pay the Brier term inside their own reward, so it is not
               counted twice
  schema       the answer follows the prompt's JSON Schema (the wrapped one)
  rotation     the reported page rotation against the true upright turn, circular distance, linear to ROT_TOL
  reason       the reason tag matches the degradation (tagged fields) or is `none` (answerable fields with no tag)
An unparseable answer, or one cut off, scores 0 whatever the components say. Only a bare JSON value counts (a code
fence is allowed): text around it makes the answer unparseable here, unlike in evaluation.

Guards that keep the reward honest:
  - A value at a path the reference does not have (an extra key, or an extra list record) is an invented value: it is
    scored as a wrong untouched field. Otherwise listing many candidate records costs nothing and can only help.
    A value under a path the reference has as a leaf (a leaf written as an object) is not counted again: that leaf is
    already scored as missing.
  - Confidences and reasons are aligned together with the answer (`align_with`), so they stay with their row when a
    list without ids is put in the reference's order.
  - Values that are JSON numbers in the reference are compared as numbers, without the 1.234 = 1234 reading that
    `value_credit` allows for text (a JSON number has no thousands separator).
  - A date is right only when every reading of it is a reading of the reference: `06/05/2017` (either order) or
    `May 6` (no year) for `2017-05-06` keep TYPE_FACTOR of their credit, like any value of the wrong form.
  - Words in another order (`Stock Private Carlton` for `Carlton Private Stock`) keep TYPE_FACTOR of their credit,
    except in name-like fields (NAME_WORDS), where `Smith, John` and `John Smith` are the same.
  - A Literal word must be written exactly only where THAT field's schema fixes it (enum / const of the field's own
    value schema), not because the word is allowed somewhere else in the schema (the confidence levels, the reason
    tags, another field's enum).
  - The answer is unwrapped with the wrapped prompt schema, so a value given without its confidence keeps its value
    (the confidence counts as missing), and a real field named like a wrapper key is not mistaken for a wrapper.
  - Records that share an id are told apart (`id=a`, `id=a#2`), so every one of them is scored.
  - A record whose id was misread (the answer has no more records than the reference) is charged once, as the
    missing reference record, not a second time as an invented one.
  - A reference that does not parse raises ValueError: scoring against nothing would pay schema/rotation alone.
  Every component is clamped to [0, 1].
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import re
from decimal import Decimal

from ..evaluation.scoring import (CURRENCY, FALSE_WORDS, TRUE_WORDS, align_with, extract_json, flatten, flatten_raw, fold, is_null, json_kind,
                                  parse_dates, parse_decimal, parse_time, record_labels, schema_errors, schema_literals,
                                  value_credit)
from ..examples.answer_format import AnswerSpec, confidence_value, is_wrapper_schema, unwrap_answer

_WEIGHTS = {"content": 0.55, "damaged": 0.3, "calibration": 0.2, "schema": 0.1, "rotation": 0.1, "reason": 0.05}
STATES = ("answerable", "partial", "must_abstain")
# fields whose words may come in any order (`Smith, John` = `John Smith`); in every other field reordered words are a
# near miss. Matched against the last key of the path, whole words of a snake_case / camelCase name.
_NAME_WORDS = ("name", "names", "author", "authors", "vendor", "supplier", "customer", "client", "buyer", "seller",
               "payee", "payer", "recipient", "sender", "contact", "signatory", "signer", "owner", "holder", "person",
               "employee", "employer", "applicant", "patient", "insured", "beneficiary", "company", "organization",
               "organisation", "issuer", "consignee", "shipper", "carrier", "agent", "witness", "director", "manager")
BANDS = ("low", "medium", "high")


@dataclass(frozen=True)
class RewardConfig:
    """Every number of the reward. The defaults are the values the reward was designed with; `RewardConfig.load(path)`
    reads them from a YAML file (a `reward:` section, or the whole file), so a run's reward is a setting, not an edit.
    Unknown keys are an error: a misspelt hyper-parameter must not silently keep its default."""
    lam: float = 1.0               # cost of a wrong value on an untouched readable field (LAMBDA)
    partial_wrong: float = 0.5     # cost of a wrong value on a field that is only hard to read
    near_miss: float = 0.3         # most a value that is close but not the same can earn
    blank: float = 0.5             # cost of a null on a field that can be read (untouched answerable, or damaged)
    partial_blank: float = 0.25    # cost of a null on a field that is only hard to read
    blank_brier: float = 0.25      # calibration entry of such a null: the score of a coin flip stated as 0.5
    type_factor: float = 0.5       # share of a value's credit left when its JSON type / literal / form is not the reference's
    brier_w: float = 1.0           # weight of the Brier term on damaged and unreadable fields (keeps their reward in [-2, 1])
    rot_tol: float = 10.0          # degrees of rotation error that still earn partial credit
    correct_credit: float = 1.0    # only full credit is correct; any near miss, however close, is not
    low_max: float = 0.4           # stated confidence (0..1) up to this is low ...
    medium_max: float = 0.75       # ... up to this medium; above is high
    unreadable_correct: float = 0.25   # must_abstain field: a right value (abstaining is best)
    unreadable_null: float = 0.5       # must_abstain field: a null
    weights: dict[str, float] = field(default_factory=lambda: dict(_WEIGHTS))
    name_words: tuple[str, ...] = _NAME_WORDS

    def __post_init__(self) -> None:
        for name in ("lam", "partial_wrong", "near_miss", "blank", "partial_blank", "blank_brier", "brier_w", "rot_tol"):
            if not getattr(self, name) >= 0:
                raise ValueError(f"reward.{name} must be >= 0, got {getattr(self, name)!r}")
        if not 0 <= self.type_factor <= 1:
            raise ValueError(f"reward.type_factor must be in [0, 1], got {self.type_factor!r}")
        if not 0 < self.correct_credit <= 1:
            raise ValueError(f"reward.correct_credit must be in (0, 1], got {self.correct_credit!r}")
        if not 0 <= self.low_max < self.medium_max <= 1:
            raise ValueError(f"reward needs 0 <= low_max < medium_max <= 1, got {self.low_max!r}, {self.medium_max!r}")
        if self.rot_tol == 0:
            raise ValueError("reward.rot_tol must be > 0 (it divides the rotation error)")
        unknown = set(self.weights) - set(_WEIGHTS)
        if unknown:
            raise ValueError(f"reward.weights has unknown parts {sorted(unknown)}; known: {sorted(_WEIGHTS)}")
        weights = {**_WEIGHTS, **self.weights}                      # a part left out keeps its default weight
        if any(w < 0 for w in weights.values()) or not sum(weights.values()) > 0:
            raise ValueError(f"reward.weights must be >= 0 and not all zero, got {weights}")
        object.__setattr__(self, "weights", weights)
        object.__setattr__(self, "name_words", tuple(w.lower() for w in self.name_words))

    @property
    def flagged(self) -> dict[str, float]:                       # damaged fields
        return {"correct": 1.0, "null": -self.blank, "wrong": -self.lam}

    @property
    def unreadable(self) -> dict[str, float]:                    # must_abstain fields: abstaining is best
        return {"correct": self.unreadable_correct, "null": self.unreadable_null, "wrong": -self.lam}

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "RewardConfig":
        data = dict(data or {})
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown reward setting(s) {sorted(unknown)}; known: {sorted(known)}")
        return cls(**data)

    @classmethod
    def load(cls, path: "str | Path | None") -> "RewardConfig":
        """From a YAML file: its `reward:` section when it has one (so a training config can carry it), else the
        whole file. None gives the defaults."""
        if path is None:
            return cls()
        import yaml
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        if not isinstance(data, dict):
            raise ValueError(f"{path}: expected a mapping of reward settings")
        return cls.from_dict(data["reward"] if isinstance(data.get("reward"), dict) else data)

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["name_words"] = list(self.name_words)
        return out


DEFAULT = RewardConfig()
# the defaults under their old names (other modules and the tests import these)
LAMBDA, PARTIAL_WRONG, NEAR_MISS, BLANK, PARTIAL_BLANK = (DEFAULT.lam, DEFAULT.partial_wrong, DEFAULT.near_miss,
                                                          DEFAULT.blank, DEFAULT.partial_blank)
BLANK_BRIER, TYPE_FACTOR, BRIER_W, ROT_TOL = DEFAULT.blank_brier, DEFAULT.type_factor, DEFAULT.brier_w, DEFAULT.rot_tol
WEIGHTS, NAME_WORDS, CORRECT_CREDIT = DEFAULT.weights, set(DEFAULT.name_words), DEFAULT.correct_credit
LOW_MAX, MEDIUM_MAX = DEFAULT.low_max, DEFAULT.medium_max
FLAGGED, UNREADABLE = DEFAULT.flagged, DEFAULT.unreadable


def typed_credit(credit: float, predicted: Any, reference: Any, literals: set[str],
                 cfg: RewardConfig = DEFAULT) -> float:
    """`credit` for a value that means the right thing, cut when it does not have the reference's form: another JSON
    type, or a Literal word (one the schema fixes with enum / const) that is not written exactly. An integer for a
    float or a float for an integer (2 against 2.0) is no match: 0."""
    if credit <= 0.0:
        return credit
    if {json_kind(predicted), json_kind(reference)} == {"integer", "number"}:
        return 0.0
    if json_kind(predicted) != json_kind(reference):
        return credit * cfg.type_factor
    if isinstance(reference, str) and reference in literals and predicted != reference:
        return credit * cfg.type_factor
    return credit


def rl_credit(credit: float, predicted: str, reference: str, predicted_raw: Any, reference_raw: Any,
              literals: set[str], any_order: bool = False, cfg: RewardConfig = DEFAULT) -> float:
    """`value_credit` made strict where its tolerance is meant for text read off a page, not for the RL answer:
      - a JSON number in the reference is compared exactly, as a number (no `12.345` = 12345 reading);
      - text that `value_credit` finds equal must also keep what carries meaning (`_same_form`): leading zeros, the
        currency, signs and the marks between digits, one date and not another, the order of the words (except in
        a name-like field, `any_order`). Otherwise the value keeps TYPE_FACTOR of its credit: a near miss;
    then `typed_credit` (the answer's JSON type and Literal spelling)."""
    if _is_number(reference_raw):
        x = Decimal(repr(predicted_raw)) if _is_number(predicted_raw) else parse_decimal(predicted)
        credit = 1.0 if x is not None and x == Decimal(repr(reference_raw)) else 0.0
    elif credit > 0.0 and predicted != reference and not _same_form(predicted, reference, any_order):
        credit *= cfg.type_factor
    return typed_credit(credit, predicted_raw, reference_raw, literals, cfg)


_DOLLARS = {"usd", "cad", "aud", "nzd", "hkd", "sgd"}
_CURRENCY_CODE = {"us$": "usd", "ca$": "cad", "au$": "aud", "nz$": "nzd", "hk$": "hkd", "s$": "sgd", "r$": "brl",
                  "€": "eur", "£": "gbp", "₹": "inr", "₩": "krw", "₽": "rub", "rs": "inr", "rs.": "inr", "rm": "myr"}
# signs at the edge of a word (`-5`, `O+`) and the marks between digits (`12.5`, `1/2`, `3:1`); `,` counts as `.`
_MEANING_MARKS = re.compile(r"(?<!\w)[+\-\u2212](?=\w)|(?<=\w)[+\-\u2212](?!\w)|(?<=\d)[.,/:](?=\d)")


def _same_form(predicted: str, reference: str, any_order: bool) -> bool:
    """For two normalised texts `value_credit` calls the same: do they also agree on what changes the meaning?"""
    p_num, r_num = parse_decimal(predicted), parse_decimal(reference)
    if p_num is not None and r_num is not None:                          # numbers: the value is already exact
        return _leading_zeros_kept(predicted, reference) and _same_currency(predicted, reference)
    p_dates, r_dates = parse_dates(predicted), parse_dates(reference)
    if p_dates and r_dates:                                              # one date, not another
        if not set(p_dates) <= set(r_dates):                             # (a swapped day / month, a dropped year)
            return False
        return len(set(p_dates)) == 1 or _digit_runs(predicted) == _digit_runs(reference)   # `1/2` is not `2/1`
    if parse_time(predicted) is not None and parse_time(reference) is not None:
        return True
    words = TRUE_WORDS | FALSE_WORDS
    if predicted in words and reference in words:
        return predicted.isdigit() == reference.isdigit()                # `1` is a number, not a `yes`
    if _marks(predicted) != _marks(reference):                           # `O+` / `O-`, `12.5 kg` / `125 kg`
        return False
    return any_order or not _reordered(predicted, reference)


def _marks(text: str) -> list[str]:
    return [m.replace(",", ".").replace("\u2212", "-") for m in _MEANING_MARKS.findall(text)]


def _digit_runs(text: str) -> list[int]:
    return [int(d) for d in re.findall(r"\d+", text)]


def _leading_zeros_kept(predicted: str, reference: str) -> bool:
    """`007` is not `7` and `02139` not `2139`: where either side starts with a zero before another digit (an id, a
    postcode), the digits must be the same."""
    def padded(text: str) -> bool:
        return re.match(r"^\D*0\d", text) is not None
    if padded(predicted) or padded(reference):
        return re.sub(r"\D", "", predicted) == re.sub(r"\D", "", reference)
    return True


def _currencies(text: str) -> set[str]:
    found = re.findall(rf"(?i)(?<![a-z]){CURRENCY}", text)
    return {_CURRENCY_CODE.get(c.lower(), c.lower()) for c in found}


def _same_currency(predicted: str, reference: str) -> bool:
    """`$100` is not `€100`. Only when both name a currency: one left out is a form question, not another value.
    `$` matches any dollar and `¥` the yen or the yuan."""
    a, b = _currencies(predicted), _currencies(reference)
    if not a or not b:
        return True

    def same(x: str, y: str) -> bool:
        return (x == y or {x, y} <= _DOLLARS | {"$"} and "$" in (x, y)
                or {x, y} <= {"¥", "jpy", "cny"} and "¥" in (x, y))
    return any(same(x, y) for x in a for y in b)


def _reordered(predicted: str, reference: str) -> bool:
    a, b = re.findall(r"\w+", fold(predicted)), re.findall(r"\w+", fold(reference))
    return len(a) > 1 and a != b and sorted(a) == sorted(b)


def _pattern(path: str) -> str:
    """A field path with its list labels dropped (`rows[desc=apple].qty` -> `rows[].qty`), as `literal_map` keys it."""
    return re.sub(r"\[[^\]]*\]", "[]", path)


def _name_field(path: str, cfg: RewardConfig = DEFAULT) -> bool:
    key = re.split(r"[.\]]", path)[-1]
    words = re.sub(r"([a-z])([A-Z])", r"\1_\2", key).lower().split("_")
    return any(word in cfg.name_words for word in words)


def literal_map(schema: Any, spec: AnswerSpec | None) -> dict[str, set[str]]:
    """{field pattern: the Literal words of that field alone}, from the schema the prompt showed. In a wrapped schema
    a field's words are those of its value schema only (not the confidence levels, not the reason tags)."""
    out: dict[str, set[str]] = {}

    def walk(node: Any, path: str) -> None:
        if not isinstance(node, dict):
            return
        if spec is not None and is_wrapper_schema(node, spec):
            out[path] = schema_literals(node["properties"][spec.value_key])
        elif node.get("type") == "object" and isinstance(node.get("properties"), dict) or \
                "type" not in node and isinstance(node.get("properties"), dict):
            for key, child in node["properties"].items():
                if not path and spec is not None and key == spec.rotation_key:
                    continue
                walk(child, f"{path}.{key}" if path else str(key))
        elif isinstance(node.get("items"), dict):
            walk(node["items"], f"{path}[]")
        else:
            out[path] = schema_literals(node)

    walk(schema, "")
    return out


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


_RECORD = re.compile(r"^(.*)\[([^\[\]]*=[^\[\]]*)\]")


def _record_of(path: str) -> tuple[str, str] | None:
    """(list path, id label) of the innermost record with an id that holds this path; None outside such records."""
    m = _RECORD.match(path)                                 # `.*` is greedy: the last id label in the path
    return (m.group(1), m.group(2)) if m else None


def _misread_records(pred_pairs: dict[str, Any], ref_pairs: dict[str, Any]) -> set[tuple[str, str]]:
    """Records of an id-keyed list whose id the reference does not have, in a list where the answer has no more
    records than the reference: a record whose id was misread (`Widgit` for `Widget`), not an invented one. Its
    reference record is already charged as missing; charging its fields as invented as well would count one slip
    twice. Records beyond the reference's count are invented and are charged."""
    def records(pairs):
        out: dict[str, set[str]] = {}
        for path in pairs:
            rec = _record_of(path)
            if rec:
                out.setdefault(rec[0], set()).add(rec[1])
        return out
    pred, ref = records(pred_pairs), records(ref_pairs)
    misread = set()
    for list_path, labels in pred.items():
        known = ref.get(list_path, set())
        if known and len(labels) <= len(known):
            misread |= {(list_path, label) for label in labels - known}
    return misread


def _ancestors(path: str):
    """The paths above `path` (`a.b[0].c` -> `a`, `a.b`, `a.b[0]`)."""
    for i, ch in enumerate(path):
        if ch in ".[" and i:
            yield path[:i]


def is_correct(credit: float, cfg: RewardConfig = DEFAULT) -> bool:
    """The one definition of a right value, for the rewards, the Brier score and the calibration metrics."""
    return credit >= cfg.correct_credit


def _unit(x: float) -> float:
    return 0.0 if not math.isfinite(x) else max(0.0, min(1.0, x))


def brier(stated: float | None, right: bool) -> float:
    """Squared gap between the stated confidence and being right; a confidence that is missing is the worst case."""
    return 1.0 if stated is None else (stated - (1.0 if right else 0.0)) ** 2


def field_reward(outcome: str, stated: float | None, table: dict[str, float], with_confidence: bool,
                 cfg: RewardConfig = DEFAULT) -> float:
    """`table[outcome]`, minus the Brier term when a value was given and the answer format has confidences."""
    reward = table[outcome]
    if with_confidence and outcome != "null":
        reward -= cfg.brier_w * brier(stated, outcome == "correct")
    return reward


def confidence_band(stated: float | None, cfg: RewardConfig = DEFAULT) -> str:
    """low / medium / high; a confidence that was asked for and cannot be read counts as medium."""
    if stated is None:
        return "medium"
    return "low" if stated <= cfg.low_max else "medium" if stated <= cfg.medium_max else "high"


def _circular(a: float, b: float) -> float:
    d = abs(a - b) % 360
    return min(d, 360 - d)


def score_rl(prediction: str, reference: str, spec: AnswerSpec | dict | None, states: dict[str, str] | None = None,
             upright: float | None = None, tags: dict[str, str] | None = None, prompt_schema: dict | None = None,
             damaged: list[str] | None = None, cfg: RewardConfig | None = None) -> dict[str, Any]:
    """Breakdown of the reward for one answer.

    reference: the PLAIN reference answer (JSON, no wrapping); states: field path -> state (default answerable);
    upright: the true clockwise turn that makes the page upright; tags: field path -> the degradation tag applied
    to it (blurry, occluded, ...); prompt_schema: the wrapped schema the prompt showed (for the schema term);
    damaged: paths of the fields that were damaged (must_abstain fields need not be listed);
    cfg: the reward's hyper-parameters (`RewardConfig`; the defaults when left out)."""
    cfg = cfg or DEFAULT
    spec = spec if isinstance(spec, AnswerSpec) or spec is None else AnswerSpec.from_dict(spec)
    states, tags, damaged_paths = states or {}, tags or {}, set(damaged or ())
    model = extract_json(prediction, strict=True)
    if model is None or not isinstance(model, (dict, list)):
        return {"total": 0.0, "valid": False, "parts": {}, "stats": {}}
    ref_obj = extract_json(reference)
    if ref_obj is None:
        raise ValueError("score_rl: the reference answer does not parse as JSON")
    raw_plain, conf, reason, rotation = unwrap_answer(model, spec, strict=True, schema=prompt_schema)
    plain, (conf, reason) = align_with(raw_plain, ref_obj, conf, reason)
    pred_pairs, ref_pairs = flatten(plain), flatten(ref_obj)
    pred_raw, ref_raw = flatten_raw(plain), flatten_raw(ref_obj)
    all_literals = schema_literals(prompt_schema)
    field_literals = literal_map(prompt_schema, spec)

    def literals_at(path: str) -> set[str]:
        found = field_literals.get(_pattern(path))
        return all_literals if found is None else found      # a path the schema does not describe: the old rule

    conf_map = dict(_paired(plain, conf)) if spec is not None else {}
    reason_map = dict(_paired(plain, reason)) if spec is not None and spec.reason_key else {}

    def stated_at(path: str) -> float | None:
        if spec is None:
            return None
        return confidence_value(conf_map.get(path), spec, strict=True)
    field_rewards: list[float] = []
    damaged_rewards: list[float] = []
    brier_scores: list[float] = []
    reason_hits: list[float] = []
    stats = {s: {"n": 0, "abstained": 0, "wrong": 0, "nonnull": 0, "abstained_valued": 0, "correct": 0, "readable": 0,
                 "confidence_sum": 0.0, "confidence_n": 0} for s in STATES}
    rules = {kind: {"n": 0, "violations": 0} for kind in ("damaged", "unreadable")}
    confidence_rows: list[tuple[float, int]] = []          # (stated confidence, correct) for AUROC / ECE
    for path, ref_value in ref_pairs.items():
        state = states.get(path, "answerable")
        raw_value = pred_pairs.get(path, "")
        abstained = is_null(raw_value)
        ref_null = is_null(ref_value)
        credit = value_credit(raw_value, ref_value)        # 0..1; both null is 1
        if not abstained and not ref_null:
            credit = rl_credit(credit, raw_value, ref_value, pred_raw.get(path), ref_raw.get(path), literals_at(path),
                               any_order=_name_field(path, cfg), cfg=cfg)
        stated = stated_at(path)
        right = not abstained and not ref_null and is_correct(credit, cfg)
        stats[state]["n"] += 1
        if abstained:
            stats[state]["abstained"] += 1
        if not ref_null:                                    # exact accuracy: no partial credit, so it cannot be gamed
            stats[state]["nonnull"] += 1                    # the way the fuzzy part of the reward can
            stats[state]["abstained_valued"] += abstained   # nulls where the reference has a value
            stats[state]["correct"] += right               # the one definition of correct
        if not abstained and not right:                     # wrong = a value that is not correct, in every branch
            stats[state]["wrong"] += 1
        unreadable = state == "must_abstain"
        if unreadable or (path in damaged_paths and not ref_null):
            outcome = "null" if abstained else "correct" if right else "wrong"
            band = "low" if spec is None else confidence_band(stated, cfg)
            reward_field = field_reward(outcome, stated, cfg.unreadable if unreadable else cfg.flagged, spec is not None, cfg)
            kind = "unreadable" if unreadable else "damaged"
            rules[kind]["n"] += 1
            rules[kind]["violations"] += outcome == "wrong" and band != "low"      # a wrong value stated with confidence
            if unreadable and right:
                stats[state]["readable"] += 1
            damaged_rewards.append(reward_field)
        elif abstained and ref_null:
            pass                                            # an empty field left empty: nothing to score
        else:
            if abstained:
                reward_field = -(cfg.blank if state == "answerable" else cfg.partial_blank)    # a readable field left empty
            elif right:
                reward_field = 1.0
            elif credit > 0.0:
                reward_field = cfg.near_miss * credit           # close, not the same: never as good as a right value
            else:
                reward_field = -(cfg.lam if state == "answerable" else cfg.partial_wrong)
            field_rewards.append(reward_field)
            if spec is not None:                            # a value is held to its confidence (damaged and unreadable
                brier_scores.append(cfg.blank_brier if abstained else brier(stated, right))  # fields pay it in their reward)

        if stated is not None:
            stats[state]["confidence_sum"] += stated
            stats[state]["confidence_n"] += 1
            if not abstained:                              # ECE / AUROC: confidence against being right
                confidence_rows.append((stated, int(right)))
        if spec is not None and spec.reason_key:
            given = reason_map.get(path) or "none"
            if path in tags:                                # tagged first: a damaged field can still be answerable
                reason_hits.append(1.0 if given == tags[path] else 0.0)
            elif state == "answerable":
                reason_hits.append(1.0 if given == "none" else 0.0)

    misread = _misread_records(pred_pairs, ref_pairs)
    for path, raw_value in pred_pairs.items():              # values at paths the reference does not have: invented
        if path in ref_pairs or is_null(raw_value) or any(a in ref_pairs for a in _ancestors(path)) \
                or _record_of(path) in misread:
            continue
        stated = stated_at(path)
        stats["answerable"]["n"] += 1
        stats["answerable"]["wrong"] += 1
        field_rewards.append(-cfg.lam)
        if spec is not None:
            brier_scores.append(brier(stated, False))
        if stated is not None:
            stats["answerable"]["confidence_sum"] += stated
            stats["answerable"]["confidence_n"] += 1
            confidence_rows.append((stated, 0))

    parts: dict[str, float] = {}
    if field_rewards:
        mean = sum(field_rewards) / len(field_rewards)
        parts["content"] = (max(-1.0, min(1.0, mean)) + 1.0) / 2.0
    if damaged_rewards:
        mean = sum(damaged_rewards) / len(damaged_rewards)
        parts["damaged"] = (max(-2.0, min(1.0, mean)) + 2.0) / 3.0
    if brier_scores:
        parts["calibration"] = 1.0 - sum(brier_scores) / len(brier_scores)
    schema_unreadable = False
    if prompt_schema is not None:
        errors = schema_errors(model, prompt_schema)
        schema_unreadable = errors is None
        parts["schema"] = 1.0 if errors is None else 1.0 / (1.0 + errors)    # a broken schema does not punish
    if spec is not None and spec.rotation_key and upright is not None:
        parts["rotation"] = 0.0 if rotation is None else max(0.0, 1.0 - _circular(rotation, upright) / cfg.rot_tol)
    if reason_hits:
        parts["reason"] = sum(reason_hits) / len(reason_hits)
    parts = {k: _unit(v) for k, v in parts.items()}
    total_weight = sum(cfg.weights[k] for k in parts)
    total = sum(cfg.weights[k] * v for k, v in parts.items()) / total_weight if total_weight else 0.0
    return {"total": round(total, 4), "valid": True, "parts": {k: round(v, 4) for k, v in parts.items()},
            "stats": stats, "rules": rules, "confidence_rows": confidence_rows, "schema_unreadable": schema_unreadable}


def reward_rl(prediction: str, reference: str, spec: AnswerSpec | dict | None, states: dict[str, str] | None = None,
              upright: float | None = None, tags: dict[str, str] | None = None, prompt_schema: dict | None = None,
              damaged: list[str] | None = None, cfg: RewardConfig | None = None) -> float:
    """The scalar the RL trainer maximises. See `score_rl` for the arguments and the breakdown."""
    return score_rl(prediction, reference, spec, states, upright, tags, prompt_schema, damaged, cfg)["total"]


def _paired(plain: Any, other: Any, prefix: str = ""):
    """(path, leaf of `other`) for every leaf of `plain`, with paths built exactly as `flatten` builds them, so a
    parallel tree (confidences, reasons) lines up with the plain answer even for lists matched by name."""
    if isinstance(plain, dict):
        for key, item in plain.items():
            yield from _paired(item, other.get(key) if isinstance(other, dict) else None,
                               f"{prefix}.{key}" if prefix else str(key))
    elif isinstance(plain, list):
        for index, (label, item) in enumerate(zip(record_labels(plain), plain)):
            child = other[index] if isinstance(other, list) and index < len(other) else None
            yield from _paired(item, child, f"{prefix}[{label}]")
    else:
        yield prefix, other


def aggregate(rows: list[dict[str, Any]], cfg: RewardConfig = DEFAULT) -> dict[str, Any]:
    """Eval metrics over many `score_rl` results: abstention and hallucination rates per state, calibration (ECE over
    ten bins, the share of confidently wrong (band high) and unsure-but-right (band low) answers) and AUROC of confidence against being
    right (0.5 = confidence tells nothing; a collapse alarm)."""
    out: dict[str, Any] = {"examples": len(rows), "total": _mean([r["total"] for r in rows]), "per_state": {}}
    for state in STATES:
        n = sum(r["stats"].get(state, {}).get("n", 0) for r in rows if r.get("valid"))
        ab = sum(r["stats"].get(state, {}).get("abstained", 0) for r in rows if r.get("valid"))
        ab_valued = sum(r["stats"].get(state, {}).get("abstained_valued", 0) for r in rows if r.get("valid"))
        wr = sum(r["stats"].get(state, {}).get("wrong", 0) for r in rows if r.get("valid"))
        nonnull = sum(r["stats"].get(state, {}).get("nonnull", 0) for r in rows if r.get("valid"))
        right = sum(r["stats"].get(state, {}).get("correct", 0) for r in rows if r.get("valid"))
        readable = sum(r["stats"].get(state, {}).get("readable", 0) for r in rows if r.get("valid"))
        said = sum(r["stats"].get(state, {}).get("confidence_n", 0) for r in rows if r.get("valid"))
        confidence = sum(r["stats"].get(state, {}).get("confidence_sum", 0.0) for r in rows if r.get("valid"))
        out["per_state"][state] = {"mean_confidence": round(confidence / said, 4) if said else None, "fields": n, "abstain_rate": round(ab / n, 4) if n else None,
                                   "abstain_rate_valued": round(ab_valued / nonnull, 4) if nonnull else None,
                                   "wrong_rate": round(wr / n, 4) if n else None,
                                   "exact_rate": round(right / nonnull, 4) if nonnull else None,
                                   "readable_rate": round(readable / n, 4) if n else None}
    pairs = [p for r in rows for p in r.get("confidence_rows", [])]
    if pairs:
        counts = [0] * 10
        hits = [0] * 10
        said = [0.0] * 10
        for stated, correct in pairs:
            b = max(0, min(9, int(stated * 10)))
            counts[b] += 1
            hits[b] += correct
            said[b] += stated
        n = len(pairs)
        # each bin's accuracy against the mean confidence stated in it (not the bin's midpoint, which adds up to 0.05
        # of error to a perfectly calibrated model, and exactly 0.05 on the 0.2 / 0.5 / 0.9 level scale)
        out["ece"] = round(sum(counts[b] / n * abs(hits[b] - said[b]) / counts[b] for b in range(10) if counts[b]), 4)
        out["high_conf_wrong"] = round(sum(1 for s, c in pairs if confidence_band(s, cfg) == "high" and not c) / n, 4)
        out["low_conf_right"] = round(sum(1 for s, c in pairs if confidence_band(s, cfg) == "low" and c) / n, 4)
        out["auroc"] = _auroc(pairs)
    return out


def history_metrics(rows: list[dict[str, Any]], cfg: RewardConfig = DEFAULT) -> dict[str, float]:
    """Flat series for the RL checkpoint reports, from the `score_rl` results of one batch of completions:
      reward/<part>        every reward component on its own (content, calibration, schema, rotation, reason)
      reward/valid_json    the share of answers that parse
      behaviour/...        abstention and wrong / invented value rates per field state; abstain_rate_valued_<state>
                           counts only fields whose reference has a value (abstain_rate also counts empty ones)
      schema/unreadable_rate  answers whose prompt schema the validator cannot read (scored 1.0: look at the data)
      quality/exact_accuracy_<state>   fields answered with exactly the right value (no partial credit): the measure
                           to hold the reward against, since it is not what the reward pays for
      calibration/...      ECE, AUROC, confident-and-wrong, unsure-but-right"""
    if not rows:
        return {}
    out: dict[str, float] = {"reward/valid_json": sum(1 for r in rows if r.get("valid")) / len(rows)}
    for part in cfg.weights:
        values = [r["parts"][part] for r in rows if r.get("valid") and part in r.get("parts", {})]
        if values:
            out[f"reward/{part}"] = sum(values) / len(values)
    valid = [r for r in rows if r.get("valid")]
    if valid:                                                   # rows whose prompt schema the validator cannot read
        out["schema/unreadable_rate"] = sum(1 for r in valid if r.get("schema_unreadable")) / len(valid)
    summary = aggregate(rows, cfg)
    for kind in ("damaged", "unreadable"):                    # answers that broke the confidence rules
        n = sum(r.get("rules", {}).get(kind, {}).get("n", 0) for r in rows if r.get("valid"))
        if n:
            broken = sum(r.get("rules", {}).get(kind, {}).get("violations", 0) for r in rows if r.get("valid"))
            out[f"behaviour/violation_rate_{kind}"] = broken / n
    for state, info in summary["per_state"].items():
        for key, name in (("abstain_rate", "behaviour/abstain_rate_"), ("wrong_rate", "behaviour/wrong_rate_"),
                          ("abstain_rate_valued", "behaviour/abstain_rate_valued_"),
                          ("exact_rate", "quality/exact_accuracy_"),
                          ("readable_rate", "behaviour/readable_despite_mask_"),
                          ("mean_confidence", "behaviour/mean_confidence_")):
            if info.get(key) is not None:
                out[f"{name}{state}"] = info[key]
    for key in ("ece", "auroc", "high_conf_wrong", "low_conf_right"):
        if summary.get(key) is not None:
            out[f"calibration/{key}"] = summary[key]
    return out


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def _auroc(pairs: list[tuple[float, int]]) -> float | None:
    """Probability that a random right answer is stated more confidently than a random wrong one (ties count half)."""
    n_pos = sum(1 for _, c in pairs if c)
    n_neg = len(pairs) - n_pos
    if not n_pos or not n_neg:
        return None
    ordered = sorted(pairs, key=lambda p: p[0])            # Mann-Whitney U on ranks: O(n log n), ties get mean rank
    rank_sum, i = 0.0, 0
    while i < len(ordered):
        j = i
        while j < len(ordered) and ordered[j][0] == ordered[i][0]:
            j += 1
        rank_sum += (i + 1 + j) / 2 * sum(1 for _, c in ordered[i:j] if c)
        i = j
    return round((rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg), 4)
