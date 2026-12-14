"""The SFT cleaning step: SFT learns what the label says, so a label that is wrong, broken or cut off must never reach it.

    python -m train.examples.clean data/export --splits train val --preset structured --report data/export/clean.json
    python -m train.train ... --clean-data                  # train.py then reads {split}.clean.jsonl

Every example each record can produce (all enabled tasks, a few seeds, so the schema / output formats vary) goes
through `train.rl.validate.sft_problems`. A record with any "drop" problem is left out of `{split}.clean.jsonl`
whole, because every example of it is built from the same label. Exit code 1 when anything was dropped.

RL is the opposite and is NOT cleaned: it degrades pages and keeps imperfect references on purpose, so the policy
learns to doubt a blurred field and to survive a wrong label. Clean the SFT export; leave the RL data to
`train.rl.validate`, which only drops rows that would teach or reward something impossible.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from decimal import Decimal
from pathlib import Path
from typing import Any

from ..evaluation.scoring import YEAR_RANGE, _number_readings, parse_dates, parse_decimal
from ..rl.data import squash
from ..rl.validate import DROP, MIN_CHECKED, NOT_ON_PAGE_SHARE, sft_problems
from .render import _JSON_TYPE, typed_value

MIN_PAGE_CHARS = 30          # a record whose page text is shorter has none worth comparing the answer with
FIELD_POLICIES = ("drop-field", "drop-record", "warn")
_EMAIL_NAME = re.compile(r"e[-_ ]?mail|courriel|[eé]lectronique", re.IGNORECASE)


def _is_english(language: Any) -> bool:
    return not language or str(language).lower().startswith("en")


def field_problems(record: dict) -> dict[int, tuple[str, str]]:
    """{index of a field: (kind, detail)} for the extracted fields whose label would be wrong or unstable. The schema
    and the answer are both built by `typed_value` from the same text, so they always agree, and the schema check cannot
    see these; they are read from the source field instead:
      type_fallback     declared number / boolean, but the text is not one, so the field is a number in one document
                        and a string in the next (`12 kg`, `ten`, an id of 20 digits): the model cannot know which
      number_misread    the text is a number written the other way, and `typed_value` reads another value
                        (`12,5` -> 125.0, `1.234,50` -> 1.2345)
      number_ambiguous  `12,345` / `12.345` in a document that is not English: 12345 or 12.345, the label guesses
      impossible_date   a date whose year cannot be (`21321121` reads as 2132): a mistyped label
      no_content        a text value with no letter or digit (`"`, `-`): a stray mark, not something a question can ask for
      wrong_kind        a field named e-mail whose value has no `@` (`Colin`, an address, a phone number): the value
                        belongs to another field, so "what is the e-mail?" would teach a wrong answer"""
    out: dict[int, tuple[str, str]] = {}
    for index, field in enumerate(record.get("fields") or []):
        if field.get("status") != "extracted":
            continue
        kind, value = typed_value(field)
        declared = _JSON_TYPE.get(field.get("data_type"), "string")
        text = str(field.get("normalized_value") or field.get("raw_value") or "").strip()
        year = next((y for y, _, _ in parse_dates(text)[:1]), None) if kind == "string" else None
        if kind == "string" and text and not any(c.isalnum() for c in text):
            out[index] = ("no_content", f"{field.get('name')}: {text!r} has no letter or digit")
        elif kind == "string" and text and _EMAIL_NAME.search(str(field.get("name") or "")) and "@" not in text:
            out[index] = ("wrong_kind", f"{field.get('name')}: {text!r} is not an e-mail address")
        elif year is not None and not YEAR_RANGE[0] <= year <= YEAR_RANGE[1]:
            out[index] = ("impossible_date", f"{field.get('name')}: {text!r} reads as year {year}")
        elif declared in ("number", "boolean") and kind == "string" and text:
            out[index] = ("type_fallback", f"{field.get('name')}: declared {declared}, label is the text {text!r}")
        elif kind == "number":
            parsed = parse_decimal(text)
            readings = _number_readings(text, parsed) if parsed is not None else []
            if readings and Decimal(repr(value)) not in readings:
                out[index] = ("number_misread", f"{field.get('name')}: {text!r} is labelled {value!r}")
            elif len(set(readings)) > 1 and not _is_english(record.get("language")):
                out[index] = ("number_ambiguous", f"{field.get('name')}: {text!r} is 12345 or 12.345 here")
    return out


def repair_record(record: dict, policy: str = "drop-field") -> tuple[dict | None, dict[int, tuple[str, str]]]:
    """(record to use, its field problems). `drop-field`: the bad fields are taken out of the record, so nothing is
    learned about them (a null would teach "absent" for something on the page); `drop-record`: the whole record is
    left out (None); `warn`: counted only."""
    bad = field_problems(record)
    if not bad or policy == "warn":
        return record, bad
    if policy == "drop-record":
        return None, bad
    return dict(record, fields=[f for i, f in enumerate(record["fields"]) if i not in bad]), bad


def page_text(record: dict) -> list[str] | None:
    """The page text the record carries (None when it has none worth comparing an answer with)."""
    texts = [t for t in (record.get("text") or []) if isinstance(t, str)]
    return texts if sum(len(t) for t in texts) >= MIN_PAGE_CHARS else None


def page_support(record: dict) -> str | None:
    """Why the record's labels do not belong to its page, or None. Asked of what was transcribed (`raw_value`), not of
    the generated answers: those also hold text no page prints (a chart's `key_insight`, `trend`) and rewritten values
    (a number without its `R`, an ISO date). A value counts as there when its characters, or each of its words, occur
    anywhere in the page text, so `24.99` in `24.99R` or `111` in `第111/152页` are found. Booleans (a ticked box) and
    values under 3 characters (found by chance) are not asked. Much weaker than the RL check on purpose: it only has to
    catch a label made for another page, or invented."""
    texts = page_text(record)
    if texts is None:
        return None
    page = squash("\n".join(texts))
    checked = missing = 0
    for field in record.get("fields") or []:
        raw = str(field.get("raw_value") or "")
        if field.get("status") != "extracted" or field.get("data_type") == "boolean" or len(squash(raw)) < 3:
            continue
        checked += 1
        if squash(raw) not in page and not all(squash(word) in page for word in raw.split()):
            missing += 1
    if checked >= MIN_CHECKED and missing / checked >= NOT_ON_PAGE_SHARE:
        return f"{missing} of {checked} values are not on the page: another page's label, or invented"
    return None


def clean_records(records: list[dict], processor: Any, seeds: tuple[int, ...] = (0, 1, 2),
                  count_tokens: Any = None, max_answer_tokens: int | None = None, fields: str = "drop-field",
                  page_check: bool = True) -> tuple[list[dict], list[dict], dict[str, Any]]:
    """(kept, dropped, report). A record is dropped when any example it yields has a drop problem. Before that its
    fields are checked (`field_problems`, handled as `fields` says: a kept record may come back without its bad
    fields). With `page_check`, a record that carries its page text is also asked whether its transcribed values are on
    that page (`page_support`): most of them missing means the label is for another page or invented. The report counts
    problems by kind, task and source, the removed fields by kind and source, and keeps the first of each kind."""
    if fields not in FIELD_POLICIES:
        raise ValueError(f"fields must be one of {FIELD_POLICIES}")
    kept, dropped = [], []
    counts: Counter = Counter()
    field_counts: Counter = Counter()
    first: dict[str, dict[str, str]] = {}
    for original in records:
        source = str(original.get("id", "")).split(":")[0]
        record, bad = repair_record(original, fields)
        for kind, detail in bad.values():
            field_counts[(kind, source)] += 1
            first.setdefault(kind, {"id": str(original.get("id")), "detail": detail})
        if record is None:
            dropped.append(original)
            continue
        try:
            examples = [e for seed in seeds for e in processor.expand(record, seed=seed)]
        except Exception as error:                              # a record the processor cannot even read
            counts[("expand_failed", "-", source)] += 1
            first.setdefault("expand_failed", {"id": str(record.get("id")), "detail": repr(error)})
            dropped.append(original)
            continue
        if not examples:
            counts[("no_examples", "-", source)] += 1
            first.setdefault("no_examples", {"id": str(record.get("id")), "detail": "no enabled task applies"})
            dropped.append(original)
            continue
        unsupported = page_support(record) if page_check else None
        if unsupported:
            counts[("answer_not_on_page", "-", source)] += 1
            first.setdefault("answer_not_on_page", {"id": str(record.get("id")), "detail": unsupported})
        bad_record = bool(unsupported)
        for example in examples:
            for problem in sft_problems(example, count_tokens=count_tokens,
                                        max_answer_tokens=max_answer_tokens, lenient=bool(record.get("prebuilt"))):
                if problem.level != DROP:
                    continue
                bad_record = True
                counts[(problem.kind, example.get("task", "?"), source)] += 1
                first.setdefault(problem.kind, {"id": str(record.get("id")), "task": example.get("task", "?"),
                                                "path": problem.path, "detail": problem.detail})
        (dropped if bad_record else kept).append(original if bad_record else record)
    report = {"records": len(records), "kept": len(kept), "dropped": len(dropped),
              "problems": [{"kind": k, "task": t, "source": src, "examples": n} for (k, t, src), n in counts.most_common()],
              "fields_removed" if fields == "drop-field" else "fields_flagged":
                  [{"kind": k, "source": src, "fields": n} for (k, src), n in field_counts.most_common()],
              "first": first}
    return kept, dropped, report


def clean_split(root: Path, split: str, processor: Any, **kw: Any) -> dict[str, Any]:
    """Clean `root/{split}.jsonl` into `root/{split}.clean.jsonl` (and the drops into `{split}.dropped.jsonl`)."""
    source = root / f"{split}.jsonl"
    records = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
    kept, dropped, report = clean_records(records, processor, **kw)
    for name, part in ((f"{split}.clean.jsonl", kept), (f"{split}.dropped.jsonl", dropped)):
        (root / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in part), encoding="utf-8")
    return {"split": split, **report}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("root", type=Path, help="the labeller export folder (has train.jsonl, val.jsonl)")
    parser.add_argument("--splits", nargs="+", default=["train", "val"])
    parser.add_argument("--preset", default="structured")
    parser.add_argument("--descriptions", default=None)
    parser.add_argument("--seeds", type=int, default=3, help="how many example draws per record to check")
    parser.add_argument("--fields", choices=FIELD_POLICIES, default="drop-field",
                        help="a field whose label is unstable or misread (a number that fell back to text, `12,5` read "
                             "as 125): take it out of the record (default), drop the whole record, or only report it")
    parser.add_argument("--no-page-check", action="store_true",
                        help="do not ask whether the answers are on the record's own page text")
    parser.add_argument("--report", type=Path, help="write the report (JSON) here; it is printed either way")
    args = parser.parse_args(argv)
    from ..processors import DatasetProcessor
    processor = DatasetProcessor(preset=args.preset, descriptions=args.descriptions)
    reports = [clean_split(args.root, split, processor, seeds=tuple(range(args.seeds)), fields=args.fields,
                          page_check=not args.no_page_check)
               for split in args.splits if (args.root / f"{split}.jsonl").exists()]
    text = json.dumps(reports, ensure_ascii=False, indent=2)
    if args.report:
        args.report.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 1 if any(r["dropped"] for r in reports) else 0


if __name__ == "__main__":
    sys.exit(main())
