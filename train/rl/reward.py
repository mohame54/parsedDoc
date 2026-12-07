"""Reward for the RL answers (extended format, see train/examples/answer_format.py). Plain SFT scoring is in train/evaluation/gen_eval.py and
is not changed by this module.

Every reference field has a state, set when the example was built (train/rl/data.py):
  answerable   the field is readable.
  partial      the field is hard to read.
  must_abstain the field is unreadable on this page.
and some fields are also marked `damaged`: blurred, re-compressed or covered, but not proven unreadable.

How a field is scored depends on what happened to it. Confidence is read on a 0..1 scale (low / medium / high are
only the 0.2 / 0.5 / 0.9 of the `level` scale, and the bands used for the violation metrics).

  One definition of "correct": the same value (credit >= CORRECT_CREDIT). It is used by every reward, by the Brier
  score and by the calibration metrics. A near miss is not correct.

  untouched (answerable): correct +1, a near miss at most +NEAR_MISS, null 0, wrong -LAMBDA. A field that is null in
                 the reference and left null is not scored.
  untouched but hard to read (partial, not marked damaged): the same, but wrong costs only -PARTIAL_WRONG.
  damaged (blurred, re-compressed or covered, but not proven unreadable): correct +1, null 0, wrong -LAMBDA, minus
                 BRIER_W * (confidence - was_right)^2 on every value that was given.
  must_abstain: null +0.5, correct +0.25, wrong -LAMBDA, minus the same Brier term on every value that was given. Even a
                 right guess never beats abstaining, whatever the confidence: the page says the field cannot be read.

  The Brier term is a proper scoring rule (RLCR, Damani et al. 2025): the expected reward is highest when the stated
  confidence equals the real chance of being right, so no band is better than another whatever the model knows. A
  confidence that is missing or cannot be read costs the worst Brier score (1.0). The plain format states no
  confidence, so it has no Brier term: its tables are the same without it.

Components, each in [0, 1], averaged with weights (a component that does not apply is left out and the rest are
renormalised):
  content      the untouched fields, mean reward clipped to [-1, 1] and mapped to [0, 1]
  damaged      the damaged and must_abstain fields, mean reward mapped from [-2, 1] to [0, 1]. Kept apart so that one
               confident wrong value is not diluted by the many clean fields of the page
  calibration  the untouched fields answered with a value: 1 - mean Brier score of the stated confidence against being
               right (a missing confidence scores 1.0, so leaving it out cannot raise the reward). The damaged and
               unreadable fields pay the same Brier term inside their own reward, so it is not counted twice
  schema       the answer follows the prompt's JSON Schema (the wrapped one)
  rotation     the reported page rotation against the true upright turn, circular distance, linear to ROT_TOL
  reason       the reason tag matches the degradation (flagged fields) or is `none` (readable fields)
An unparseable answer, or one cut off, scores 0 whatever the components say. Only a bare JSON value counts (a code
fence is allowed): text around it makes the answer unparseable here, unlike in evaluation.
"""
from __future__ import annotations

from typing import Any

from ..evaluation.scoring import align, extract_json, flatten, is_null, record_label, schema_score, value_credit
from ..examples.answer_format import AnswerSpec, confidence_value, unwrap_answer

LAMBDA = 1.0          # cost of a wrong value on an untouched readable field
PARTIAL_WRONG = 0.5   # cost of a wrong value on a field that is only hard to read
NEAR_MISS = 0.3       # most a value that is close but not the same can earn
BRIER_W = 1.0         # weight of the Brier term on damaged and unreadable fields (keeps their reward in [-2, 1])
ROT_TOL = 10.0        # degrees of rotation error that still earn partial credit
WEIGHTS = {"content": 0.55, "damaged": 0.3, "calibration": 0.2, "schema": 0.1, "rotation": 0.1, "reason": 0.05}
STATES = ("answerable", "partial", "must_abstain")
CORRECT_CREDIT = 0.99             # a value at least this good is correct; anything less is not
LOW_MAX, MEDIUM_MAX = 0.4, 0.75   # stated confidence (0..1) up to these is low / medium; above is high
BANDS = ("low", "medium", "high")
FLAGGED = {"correct": 1.0, "null": 0.0, "wrong": -LAMBDA}                   # damaged fields
UNREADABLE = {"correct": 0.25, "null": 0.5, "wrong": -LAMBDA}               # must_abstain fields: abstaining is best


def is_correct(credit: float) -> bool:
    """The one definition of a right value, for the rewards, the Brier score and the calibration metrics."""
    return credit >= CORRECT_CREDIT


def brier(stated: float | None, right: bool) -> float:
    """Squared gap between the stated confidence and being right; a confidence that is missing is the worst case."""
    return 1.0 if stated is None else (stated - (1.0 if right else 0.0)) ** 2


def field_reward(outcome: str, stated: float | None, table: dict[str, float], with_confidence: bool) -> float:
    """`table[outcome]`, minus the Brier term when a value was given and the answer format has confidences."""
    reward = table[outcome]
    if with_confidence and outcome != "null":
        reward -= BRIER_W * brier(stated, outcome == "correct")
    return reward


def confidence_band(stated: float | None) -> str:
    """low / medium / high; a confidence that was asked for and cannot be read counts as medium."""
    if stated is None:
        return "medium"
    return "low" if stated <= LOW_MAX else "medium" if stated <= MEDIUM_MAX else "high"


def _circular(a: float, b: float) -> float:
    d = abs(a - b) % 360
    return min(d, 360 - d)


def score_rl(prediction: str, reference: str, spec: AnswerSpec | dict | None, states: dict[str, str] | None = None,
             upright: float | None = None, tags: dict[str, str] | None = None, prompt_schema: dict | None = None,
             damaged: list[str] | None = None) -> dict[str, Any]:
    """Breakdown of the reward for one answer.

    reference: the PLAIN reference answer (JSON, no wrapping); states: field path -> state (default answerable);
    upright: the true clockwise turn that makes the page upright; tags: field path -> the degradation tag applied
    to it (blurry, occluded, ...); prompt_schema: the wrapped schema the prompt showed (for the schema term);
    damaged: paths of the fields that were damaged (must_abstain fields need not be listed)."""
    spec = spec if isinstance(spec, AnswerSpec) or spec is None else AnswerSpec.from_dict(spec)
    states, tags, damaged_paths = states or {}, tags or {}, set(damaged or ())
    model = extract_json(prediction, strict=True)
    if model is None or not isinstance(model, (dict, list)):
        return {"total": 0.0, "valid": False, "parts": {}, "stats": {}}
    ref_obj = extract_json(reference)
    plain, conf, reason, rotation = unwrap_answer(model, spec)
    plain = align(plain, ref_obj) if ref_obj is not None else plain
    pred_pairs, ref_pairs = flatten(plain), flatten(ref_obj if ref_obj is not None else {})

    conf_map = dict(_paired(plain, conf)) if spec is not None else {}
    reason_map = dict(_paired(plain, reason)) if spec is not None and spec.reason_key else {}
    field_rewards: list[float] = []
    damaged_rewards: list[float] = []
    brier_scores: list[float] = []
    reason_hits: list[float] = []
    stats = {s: {"n": 0, "abstained": 0, "wrong": 0, "nonnull": 0, "correct": 0, "readable": 0,
                 "confidence_sum": 0.0, "confidence_n": 0} for s in STATES}
    rules = {kind: {"n": 0, "violations": 0} for kind in ("damaged", "unreadable")}
    confidence_rows: list[tuple[float, int]] = []          # (stated confidence, correct) for AUROC / ECE
    for path, ref_value in ref_pairs.items():
        state = states.get(path, "answerable")
        raw_value = pred_pairs.get(path, "")
        abstained = is_null(raw_value)
        ref_null = is_null(ref_value)
        credit = value_credit(raw_value, ref_value)        # 0..1; both null is 1
        stats[state]["n"] += 1
        if abstained:
            stats[state]["abstained"] += 1
        if not ref_null:                                    # exact accuracy: no partial credit, so it cannot be gamed
            stats[state]["nonnull"] += 1                    # the way the fuzzy part of the reward can
            if not abstained and credit >= 1.0:
                stats[state]["correct"] += 1
        stated = confidence_value(conf_map.get(path), spec) if spec is not None else None
        right = not abstained and not ref_null and is_correct(credit)
        unreadable = state == "must_abstain"
        if unreadable or (path in damaged_paths and not ref_null):
            outcome = "null" if abstained else "correct" if right else "wrong"
            band = "low" if spec is None else confidence_band(stated)
            reward_field = field_reward(outcome, stated, UNREADABLE if unreadable else FLAGGED, spec is not None)
            kind = "unreadable" if unreadable else "damaged"
            rules[kind]["n"] += 1
            rules[kind]["violations"] += outcome == "wrong" and band != "low"      # a wrong value stated with confidence
            if outcome == "wrong":
                stats[state]["wrong"] += 1
            if unreadable and right:
                stats[state]["readable"] += 1
            damaged_rewards.append(reward_field)
        elif abstained and ref_null:
            pass                                            # an empty field left empty: nothing to score
        else:
            if abstained:
                reward_field = 0.0                          # a readable field left empty
            elif right:
                reward_field = 1.0
            elif credit > 0.0:
                reward_field = NEAR_MISS * credit           # close, not the same: never as good as a right value
            else:
                reward_field = -(LAMBDA if state == "answerable" else PARTIAL_WRONG)
                stats[state]["wrong"] += 1
            field_rewards.append(reward_field)
            if spec is not None and not abstained:          # a value that was given is held to its confidence
                brier_scores.append(brier(stated, right))   # (damaged and unreadable fields pay it inside their reward)

        if stated is not None:
            stats[state]["confidence_sum"] += stated
            stats[state]["confidence_n"] += 1
            if not abstained:                              # ECE / AUROC: confidence against being right
                confidence_rows.append((stated, int(right)))
        if spec is not None and spec.reason_key:
            given = reason_map.get(path) or "none"
            if state == "answerable":
                reason_hits.append(1.0 if given == "none" else 0.0)
            elif path in tags:
                reason_hits.append(1.0 if given == tags[path] else 0.0)

    parts: dict[str, float] = {}
    if field_rewards:
        mean = sum(field_rewards) / len(field_rewards)
        parts["content"] = (max(-1.0, min(1.0, mean)) + 1.0) / 2.0
    if damaged_rewards:
        mean = sum(damaged_rewards) / len(damaged_rewards)
        parts["damaged"] = (max(-2.0, min(1.0, mean)) + 2.0) / 3.0
    if brier_scores:
        parts["calibration"] = 1.0 - sum(brier_scores) / len(brier_scores)
    if prompt_schema is not None:
        parts["schema"] = schema_score(model, prompt_schema)
    if spec is not None and spec.rotation_key and upright is not None:
        parts["rotation"] = 0.0 if rotation is None else max(0.0, 1.0 - _circular(rotation, upright) / ROT_TOL)
    if reason_hits:
        parts["reason"] = sum(reason_hits) / len(reason_hits)
    total_weight = sum(WEIGHTS[k] for k in parts)
    total = sum(WEIGHTS[k] * v for k, v in parts.items()) / total_weight if total_weight else 0.0
    return {"total": round(total, 4), "valid": True, "parts": {k: round(v, 4) for k, v in parts.items()},
            "stats": stats, "rules": rules, "confidence_rows": confidence_rows}


def reward_rl(prediction: str, reference: str, spec: AnswerSpec | dict | None, states: dict[str, str] | None = None,
              upright: float | None = None, tags: dict[str, str] | None = None, prompt_schema: dict | None = None,
              damaged: list[str] | None = None) -> float:
    """The scalar the RL trainer maximises. See `score_rl` for the arguments and the breakdown."""
    return score_rl(prediction, reference, spec, states, upright, tags, prompt_schema, damaged)["total"]


def _paired(plain: Any, other: Any, prefix: str = ""):
    """(path, leaf of `other`) for every leaf of `plain`, with paths built exactly as `flatten` builds them, so a
    parallel tree (confidences, reasons) lines up with the plain answer even for lists matched by name."""
    if isinstance(plain, dict):
        for key, item in plain.items():
            yield from _paired(item, other.get(key) if isinstance(other, dict) else None,
                               f"{prefix}.{key}" if prefix else str(key))
    elif isinstance(plain, list):
        for index, item in enumerate(plain):
            child = other[index] if isinstance(other, list) and index < len(other) else None
            yield from _paired(item, child, f"{prefix}[{record_label(item, index)}]")
    else:
        yield prefix, other


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Eval metrics over many `score_rl` results: abstention and hallucination rates per state, calibration (ECE over
    ten bins, the share of confidently wrong and unsure-but-right answers) and AUROC of confidence against being
    right (0.5 = confidence tells nothing; a collapse alarm)."""
    out: dict[str, Any] = {"examples": len(rows), "total": _mean([r["total"] for r in rows]), "per_state": {}}
    for state in STATES:
        n = sum(r["stats"].get(state, {}).get("n", 0) for r in rows if r.get("valid"))
        ab = sum(r["stats"].get(state, {}).get("abstained", 0) for r in rows if r.get("valid"))
        wr = sum(r["stats"].get(state, {}).get("wrong", 0) for r in rows if r.get("valid"))
        nonnull = sum(r["stats"].get(state, {}).get("nonnull", 0) for r in rows if r.get("valid"))
        right = sum(r["stats"].get(state, {}).get("correct", 0) for r in rows if r.get("valid"))
        readable = sum(r["stats"].get(state, {}).get("readable", 0) for r in rows if r.get("valid"))
        said = sum(r["stats"].get(state, {}).get("confidence_n", 0) for r in rows if r.get("valid"))
        confidence = sum(r["stats"].get(state, {}).get("confidence_sum", 0.0) for r in rows if r.get("valid"))
        out["per_state"][state] = {"mean_confidence": round(confidence / said, 4) if said else None, "fields": n, "abstain_rate": round(ab / n, 4) if n else None,
                                   "wrong_rate": round(wr / n, 4) if n else None,
                                   "exact_rate": round(right / nonnull, 4) if nonnull else None,
                                   "readable_rate": round(readable / n, 4) if n else None}
    pairs = [p for r in rows for p in r.get("confidence_rows", [])]
    if pairs:
        counts = [0] * 10
        hits = [0] * 10
        for stated, correct in pairs:
            b = min(9, int(stated * 10))
            counts[b] += 1
            hits[b] += correct
        n = len(pairs)
        out["ece"] = round(sum(counts[b] / n * abs(hits[b] / counts[b] - (b + 0.5) / 10)
                               for b in range(10) if counts[b]), 4)
        out["high_conf_wrong"] = round(sum(1 for s, c in pairs if s >= 0.8 and not c) / n, 4)
        out["low_conf_right"] = round(sum(1 for s, c in pairs if s < 0.5 and c) / n, 4)
        out["auroc"] = _auroc(pairs)
    return out


def history_metrics(rows: list[dict[str, Any]]) -> dict[str, float]:
    """Flat series for the RL checkpoint reports, from the `score_rl` results of one batch of completions:
      reward/<part>        every reward component on its own (content, calibration, schema, rotation, reason)
      reward/valid_json    the share of answers that parse
      behaviour/...        abstention and wrong / invented value rates per field state
      quality/exact_accuracy_<state>   fields answered with exactly the right value (no partial credit): the measure
                           to hold the reward against, since it is not what the reward pays for
      calibration/...      ECE, AUROC, confident-and-wrong, unsure-but-right"""
    if not rows:
        return {}
    out: dict[str, float] = {"reward/valid_json": sum(1 for r in rows if r.get("valid")) / len(rows)}
    for part in WEIGHTS:
        values = [r["parts"][part] for r in rows if r.get("valid") and part in r.get("parts", {})]
        if values:
            out[f"reward/{part}"] = sum(values) / len(values)
    summary = aggregate(rows)
    for kind in ("damaged", "unreadable"):                    # answers that broke the confidence rules
        n = sum(r.get("rules", {}).get(kind, {}).get("n", 0) for r in rows if r.get("valid"))
        if n:
            broken = sum(r.get("rules", {}).get(kind, {}).get("violations", 0) for r in rows if r.get("valid"))
            out[f"behaviour/violation_rate_{kind}"] = broken / n
    for state, info in summary["per_state"].items():
        for key, name in (("abstain_rate", "behaviour/abstain_rate_"), ("wrong_rate", "behaviour/wrong_rate_"),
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
    pos = [s for s, c in pairs if c]
    neg = [s for s, c in pairs if not c]
    if not pos or not neg:
        return None
    wins = 0.0
    for p in pos:
        for q in neg:
            wins += 1.0 if p > q else 0.5 if p == q else 0.0
    return round(wins / (len(pos) * len(neg)), 4)
