"""Checks every RL row before anything trains on it, and drops the rows that would teach or reward something wrong.

    python -m train.rl.validate rl_data/rl.jsonl --out rl_data/rl.clean.jsonl --report rl_data/validate.json

A "drop" problem makes the row unsafe to train on: the reference breaks its own schema or holds a value no page can
show (a NaN, an impossible date, a number too long for a float, garbled text), the field states / tags / damaged paths
do not fit the reference, the prompt shows another schema than the reward assumes, or the label is not what the reward
teaches (data.best_label: null on unreadable fields, unsure on hard ones). A "warn" problem is kept but counted (text written with stray spaces, "N/A" written where the
schema allows null, records that share an id). `check_data` (train/rl/checks.py) runs the same checks, so the data
check fails while any row would be dropped.

SFT examples (the chat format of train/examples/dataset.py) are checked by `sft_problems`: the answer is there, fits
the completion budget, and for schema extraction parses, follows the prompt's schema and passes the same value checks;
with the page's OCR text, `support_problems` also asks whether each value is printed on the page. `page_fingerprint`
and `overlapping_pages` find the same page in training and evaluation data.

Exit code: 0 when no row is dropped, 1 otherwise (2 for a usage error), so a build script can stop on it.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from ..evaluation.scoring import (YEAR_RANGE, flatten_raw, is_null, json_kind, parse_dates, parse_decimal,
                                  record_label, schema_errors, schema_from_prompt, schema_literals, squash)
from ..examples.answer_format import REASON_TAGS, AnswerSpec, schema_field_names, wrap_schema

DROP, WARN = "drop", "warn"
STATES = ("answerable", "partial", "must_abstain")
MAX_EXACT = 2 ** 53            # a float holds every whole number below this; beyond it digits are lost


@dataclass(frozen=True)
class Problem:
    level: str                 # drop | warn
    kind: str                  # a short name, counted in the report
    path: str                  # the field, or "" for the whole row
    detail: str


def _load(value: Any) -> Any:
    return json.loads(value) if isinstance(value, str) and value else (None if value == "" else value)


# ---- the reference itself -----------------------------------------------------------------------------------

def reference_problems(reference: Any, schema: dict | None, lenient: bool = False) -> list[Problem]:
    """What is wrong with one reference answer (the plain JSON, as the labels follow it) against its schema.
    `lenient`: for answers from outside this pipeline (SO-Bench): an integer for a `number` is valid JSON there (the
    float-only rule is this pipeline's own, for the RL reward), and a date may be any year (a date of birth)."""
    if not isinstance(reference, (dict, list)):
        return [Problem(DROP, "reference_not_json", "", "the reference is not a JSON object or array")]
    out: list[Problem] = []
    if schema is not None:
        errors = schema_errors(reference, schema)
        if errors is None:
            out.append(Problem(DROP, "schema_unreadable", "", "the schema is not a valid JSON Schema"))
        elif errors:
            from jsonschema import Draft202012Validator
            first = next(iter(Draft202012Validator(schema).iter_errors(reference)))
            out.append(Problem(DROP, "reference_breaks_schema", first.json_path,
                               f"{first.message} ({errors} violation{'s' if errors > 1 else ''})"))
        if not lenient:
            from .checks import type_problems                 # an int in a number field, a float in an integer one
            for problem in type_problems(reference, schema):
                path, _, detail = problem.partition(": ")
                out.append(Problem(DROP, "reference_type", path, detail))
    for path, value in flatten_raw(reference).items():
        out.extend(_value_problems(path, value, lenient))
    out.extend(_duplicate_ids(reference))
    return out


def _value_problems(path: str, value: Any, lenient: bool = False) -> list[Problem]:
    if isinstance(value, float) and not math.isfinite(value):
        return [Problem(DROP, "not_finite", path, f"{value!r} is not a JSON number")]
    if isinstance(value, (int, float)) and not isinstance(value, bool) and abs(value) >= MAX_EXACT:
        return [Problem(DROP, "number_too_long", path, f"{value!r}: a float cannot hold every digit; keep it as text")]
    if not isinstance(value, str):
        return []
    if "�" in value or any(unicodedata.category(c) in ("Cc", "Co", "Cs") for c in value if c not in "\n\t"):
        return [Problem(DROP, "garbled_text", path, f"{value!r} holds a replacement or control character")]
    for year, month, day in parse_dates(value)[:1]:
        if not lenient and year is not None and not YEAR_RANGE[0] <= year <= YEAR_RANGE[1]:
            return [Problem(DROP, "impossible_date", path, f"{value!r} reads as year {year}")]
    if is_null(value):
        return [Problem(WARN, "null_written_as_text", path,
                        f"{value!r}: the reward reads it as null, but a label teaches the model to write the text")]
    if value != value.strip() or "  " in value:
        return [Problem(WARN, "untrimmed_text", path, f"{value!r} has stray spaces")]
    return []


def _duplicate_ids(node: Any, prefix: str = "") -> list[Problem]:
    out: list[Problem] = []
    if isinstance(node, dict):
        for key, item in node.items():
            out.extend(_duplicate_ids(item, f"{prefix}.{key}" if prefix else str(key)))
    elif isinstance(node, list):
        labels = [record_label(item, i) for i, item in enumerate(node)]
        repeated = sorted({label for label in labels if "=" in label and labels.count(label) > 1})
        if repeated:
            out.append(Problem(WARN, "duplicate_record_id", prefix,
                               f"records share an id ({', '.join(repeated[:3])}): scored as id, id#2, ... in order"))
        for i, item in enumerate(node):
            out.extend(_duplicate_ids(item, f"{prefix}[{i}]"))
    return out


# ---- the row: states, tags, schema, label -------------------------------------------------------------------

def row_problems(row: dict[str, Any]) -> list[Problem]:
    """Every problem of one RL row (a line of rl.jsonl)."""
    try:
        reference = _load(row["reference"])
    except (KeyError, ValueError) as error:
        return [Problem(DROP, "reference_not_json", "", f"the reference does not parse: {error}")]
    base = _load(row.get("base_schema"))
    shown = _load(row.get("prompt_schema"))
    out = reference_problems(reference, base)
    if not isinstance(reference, (dict, list)):
        return out
    paths = flatten_raw(reference)
    states = _load(row.get("states")) or {}
    tags = _load(row.get("tags")) or {}
    damaged = _load(row.get("damaged")) or []

    for path, state in states.items():
        if path not in paths:
            out.append(Problem(DROP, "state_on_unknown_path", path, f"state {state!r} on a field the reference lacks"))
        elif state not in STATES:
            out.append(Problem(DROP, "unknown_state", path, f"{state!r} is not one of {', '.join(STATES)}"))
        elif state == "must_abstain" and is_null(paths[path]):
            out.append(Problem(DROP, "unreadable_without_value", path, "must_abstain needs the true value"))
    for path in damaged:
        if path not in paths:
            out.append(Problem(DROP, "damaged_unknown_path", path, "a damaged field the reference lacks"))
    for path, tag in tags.items():
        if path not in paths:
            out.append(Problem(DROP, "tag_on_unknown_path", path, f"tag {tag!r} on a field the reference lacks"))
        elif tag not in REASON_TAGS or tag == "none":
            out.append(Problem(DROP, "unknown_tag", path, f"{tag!r} is not a degradation tag"))
        elif states.get(path, "answerable") == "answerable":
            out.append(Problem(DROP, "tag_on_readable_field", path, f"{tag!r} on a field that is answerable"))
    upright = row.get("upright")
    if upright is not None and (isinstance(upright, bool) or not isinstance(upright, (int, float))
                                or not math.isfinite(upright) or not 0 <= upright < 360):
        out.append(Problem(DROP, "bad_upright", "", f"upright {upright!r} is not a turn in [0, 360)"))

    spec = None
    spec_data = _load(row.get("spec"))
    if spec_data:
        try:
            spec = AnswerSpec.from_dict(spec_data)
        except TypeError as error:
            out.append(Problem(DROP, "bad_spec", "", str(error)))
    if spec is not None and base is None:
        out.append(Problem(DROP, "spec_without_schema", "", "an extended format, but the prompt shows no schema"))
    elif spec is not None:
        keys = {spec.value_key, spec.confidence_key, spec.reason_key, spec.rotation_key} - {None}
        clash = keys & schema_field_names(base)
        if clash:
            out.append(Problem(DROP, "wrapper_key_clash", "", f"wrapper key(s) {sorted(clash)} are also field names"))
    if base is not None and shown is not None and shown != (wrap_schema(base, spec) if spec else base):
        out.append(Problem(DROP, "prompt_schema_mismatch", "", "the prompt shows another schema than the reward assumes"))
    if shown is not None and schema_errors({}, shown) is None:
        out.append(Problem(DROP, "prompt_schema_unreadable", "", "the prompt's schema is not a valid JSON Schema"))

    if row.get("label") is not None and not any(p.level == DROP for p in out):
        from .data import best_label
        expected = json.loads(best_label(reference, base, spec, states, tags, upright))
        try:
            label = _load(row["label"])
        except ValueError:
            label = None
        if label != expected:
            path = _first_difference(label, expected)
            out.append(Problem(DROP, "label_not_reward_target", path,
                               "the label is not what the reward teaches (null where unreadable, ...): rebuild with the current data.py"))
    return out


def _first_difference(got: Any, want: Any) -> str:
    a, b = flatten_raw(got) if isinstance(got, (dict, list)) else {"": got}, flatten_raw(want)
    for path in sorted(set(a) | set(b)):
        if path not in a or path not in b or a[path] != b[path] or json_kind(a[path]) != json_kind(b[path]):
            return path
    return ""


# ---- SFT examples -------------------------------------------------------------------------------------------

MIN_CHECKED = 3                # values an answer needs before "most are not on the page" can drop it
NOT_ON_PAGE_SHARE = 0.5        # share of checkable values missing from the page that drops the example


def sft_problems(example: dict[str, Any], ocr_texts: list[str] | None = None, count_tokens: Any = None,
                 max_answer_tokens: int | None = None, lenient: bool = False) -> list[Problem]:
    """What is wrong with one SFT example ({"task", "messages", "images"}, the answer in the last message).
    `ocr_texts`: the OCR text of its pages, for `support_problems` (left out: that check is skipped).
    `count_tokens(text) -> int` with `max_answer_tokens`: an answer longer than the completion budget is cut in
    training, and the model learns to stop in the middle of the JSON."""
    messages = example.get("messages") or []
    answer_text = messages[-1].get("content") if len(messages) >= 2 and isinstance(messages[-1], dict) else None
    if not isinstance(answer_text, str) or not answer_text.strip():
        return [Problem(DROP, "empty_answer", "", "the example has no answer to learn")]
    out: list[Problem] = []
    if count_tokens is not None and max_answer_tokens and count_tokens(answer_text) > max_answer_tokens:
        out.append(Problem(DROP, "answer_too_long", "", f"{count_tokens(answer_text)} tokens > {max_answer_tokens}: "
                                                         "cut in training, it teaches unfinished JSON"))
    if example.get("task") != "extract_to_schema":
        if "\ufffd" in answer_text:
            out.append(Problem(DROP, "garbled_text", "", "the answer holds a replacement character"))
        return out
    parts = messages[0].get("content") if isinstance(messages[0], dict) else None
    texts = [p.get("text", "") for p in parts if isinstance(p, dict) and p.get("type") == "text"] \
        if isinstance(parts, list) else [parts] if isinstance(parts, str) else []
    schema = schema_from_prompt(texts[-1]) if texts else None
    if schema is None:
        out.append(Problem(DROP, "no_schema_in_prompt", "", "a schema extraction whose prompt shows no JSON Schema"))
    try:
        answer = json.loads(answer_text)
    except ValueError:
        return out + [Problem(DROP, "answer_not_json", "", "the answer is not bare JSON")]
    out.extend(reference_problems(answer, schema, lenient))
    if ocr_texts is not None and isinstance(answer, (dict, list)):
        out.extend(support_problems(answer, ocr_texts, schema))
    return out


class PageIndex:
    """What the page's OCR text says, for fast lookups: its numbers and dates read from runs of 1-4 words (so
    `$ 1,234.50` and `30 June 2017` are found), and the text itself for `still_readable`."""

    def __init__(self, texts: list[str]):
        self.texts = texts
        self.numbers: set = set()
        self.dates: set = set()
        for text in texts:
            words = text.split()
            for size in (1, 2, 3, 4):
                for k in range(len(words) - size + 1):
                    window = " ".join(words[k:k + size])
                    for candidate in {window, window.strip(".,;:")}:
                        if size <= 3:
                            number = parse_decimal(candidate)
                            if number is not None:
                                self.numbers.add(number)
                        self.dates.update(parse_dates(candidate))

    def shows(self, value: Any) -> bool:
        from .data import printed, still_readable
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return parse_decimal(printed(value)) in self.numbers
        number = parse_decimal(value)
        if number is not None:
            return number in self.numbers
        readings = parse_dates(value)
        if readings:
            return any(r in self.dates for r in readings)
        # a value with digits must be there exactly: `INV-0043` for a printed `INV-0042` is the label error to find
        return still_readable(value, self.texts, near=not any(c.isdigit() for c in str(value)))


def support_problems(answer: Any, ocr_texts: list[str], schema: dict | None = None) -> list[Problem]:
    """Is every value of the answer printed on the page? A value OCR cannot find is a warning (OCR misses things);
    when most of an answer's values are missing, the label is probably for another page, or invented, and the
    example is dropped. Not checked: nulls, booleans (a ticked box), values the schema fixes with an enum (often a
    category the page does not spell out), and values shorter than 3 characters (found anywhere by chance)."""
    from ..rl.reward import _pattern, literal_map
    fixed = {path for path, words in literal_map(schema, None).items() if words} if schema else set()
    page = PageIndex(ocr_texts)
    checked, missing = 0, []
    for path, value in flatten_raw(answer).items():
        if value is None or isinstance(value, bool) or _pattern(path) in fixed:
            continue
        if isinstance(value, str) and (is_null(value) or len(squash(value)) < 3):
            continue
        checked += 1
        if not page.shows(value):
            missing.append(path)
    out = [Problem(WARN, "value_not_on_page", path, "OCR does not find this value on the page") for path in missing]
    if checked >= MIN_CHECKED and len(missing) / checked >= NOT_ON_PAGE_SHARE:
        out.append(Problem(DROP, "answer_not_on_page", "",
                           f"{len(missing)} of {checked} values are not on the page: another page's label, or invented"))
    return out


def page_fingerprint(image: Any) -> int:
    """A 256-bit fingerprint of a page (16 x 16 average hash): the same page scanned, resized or re-compressed gets
    nearly the same bits. Compare with `overlapping_pages`."""
    small = image.convert("L").resize((16, 16))
    pixels = [small.getpixel((x, y)) for y in range(16) for x in range(16)]
    mean = sum(pixels) / len(pixels)
    return sum(1 << i for i, p in enumerate(pixels) if p > mean)


def overlapping_pages(train: dict[str, int], held_out: dict[str, int], max_distance: int = 7) -> list[tuple]:
    """(train id, held-out id, distance) for every pair of pages whose fingerprints differ in at most `max_distance`
    bits: the same page in training and evaluation makes the evaluation score a memory test. Pigeonhole lookup:
    with 8 chunks of 32 bits, two fingerprints that close share at least one chunk exactly, so no pair is missed and
    not every pair is compared."""
    chunks = max_distance + 1
    width = 256 // chunks

    def keys(fp: int):
        return [(c, (fp >> (c * width)) & ((1 << width) - 1)) for c in range(chunks)]

    index: dict = {}
    for train_id, fp in train.items():
        for key in keys(fp):
            index.setdefault(key, []).append(train_id)
    found = []
    for held_id, fp in held_out.items():
        seen = set()
        for key in keys(fp):
            for train_id in index.get(key, ()):
                if train_id not in seen:
                    seen.add(train_id)
                    distance = bin(train[train_id] ^ fp).count("1")
                    if distance <= max_distance:
                        found.append((train_id, held_id, distance))
    return found


def validate_sft(examples: Any, ocr_texts: Any = None, **budget: Any) -> tuple[list[dict], list[dict], dict[str, Any]]:
    """`validate` for SFT examples. `ocr_texts(example) -> [page texts]` turns the on-page check on."""
    kept, dropped = [], []
    counts: Counter = Counter()
    examples_of: dict[str, dict[str, str]] = {}
    for example in examples:
        problems = sft_problems(example, ocr_texts(example) if ocr_texts else None, **budget)
        for p in problems:
            counts[(p.level, p.kind)] += 1
            examples_of.setdefault(p.kind, {"id": str(example.get("id")), **asdict(p)})
        (dropped if any(p.level == DROP for p in problems) else kept).append(example)
    report = {"examples": len(kept) + len(dropped), "kept": len(kept), "dropped": len(dropped),
              "drop": {k: n for (level, k), n in counts.most_common() if level == DROP},
              "warn": {k: n for (level, k), n in counts.most_common() if level == WARN}, "first": examples_of}
    return kept, dropped, report


# ---- many rows ----------------------------------------------------------------------------------------------

def validate(rows: list[dict[str, Any]]) -> tuple[list[dict], list[dict], dict[str, Any]]:
    """(kept rows, dropped rows, report). The report counts every problem kind and keeps one example of each."""
    kept, dropped = [], []
    counts: Counter = Counter()
    examples: dict[str, dict[str, str]] = {}
    for row in rows:
        problems = row_problems(row)
        for p in problems:
            counts[(p.level, p.kind)] += 1
            examples.setdefault(p.kind, {"id": str(row.get("id")), **asdict(p)})
        (dropped if any(p.level == DROP for p in problems) else kept).append(row)
    report = {"rows": len(rows), "kept": len(kept), "dropped": len(dropped),
              "drop": {k: n for (level, k), n in counts.most_common() if level == DROP},
              "warn": {k: n for (level, k), n in counts.most_common() if level == WARN},
              "examples": examples}
    return kept, dropped, report


def validity_checks(rows: list[dict[str, Any]]) -> list[Any]:
    """The same checks as `Check` rows for `check_data`: fails while any row would be dropped."""
    from .checks import Check
    _, dropped, report = validate(rows)

    def listing(kinds: dict[str, int]) -> str:
        return "; ".join(f"{k} x{n} (e.g. {report['examples'][k]['id']} {report['examples'][k]['path']}: "
                         f"{report['examples'][k]['detail']})" for k, n in list(kinds.items())[:4])

    detail = (f"{len(dropped)} of {len(rows)} rows are not safe to train on: {listing(report['drop'])}. Run "
              f"`python -m train.rl.validate` to drop them, or rebuild the data" if dropped
              else f"every row passes ({len(rows)})")
    if report["warn"]:
        detail += f". Warnings: {listing(report['warn'])}"
    return [Check("data validity", "fail" if dropped else "pass", detail)]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("rows", type=Path, help="an rl.jsonl")
    parser.add_argument("--out", type=Path, help="write the rows that pass here")
    parser.add_argument("--dropped", type=Path, help="write the dropped rows here, for a look")
    parser.add_argument("--report", type=Path, help="write the report (JSON) here; it is printed either way")
    args = parser.parse_args(argv)
    rows = [json.loads(line) for line in args.rows.read_text(encoding="utf-8").splitlines() if line.strip()]
    kept, dropped, report = validate(rows)
    for path, part in ((args.out, kept), (args.dropped, dropped)):
        if path:
            path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in part), encoding="utf-8")
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.report:
        args.report.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 1 if dropped else 0


if __name__ == "__main__":
    sys.exit(main())
