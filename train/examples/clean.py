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
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from ..rl.validate import DROP, sft_problems


def clean_records(records: list[dict], processor: Any, seeds: tuple[int, ...] = (0, 1, 2),
                  count_tokens: Any = None, max_answer_tokens: int | None = None
                  ) -> tuple[list[dict], list[dict], dict[str, Any]]:
    """(kept, dropped, report). A record is dropped when any example it yields has a drop problem. The report counts
    problems by kind and task, and keeps the first example of each kind for a look."""
    kept, dropped = [], []
    counts: Counter = Counter()
    first: dict[str, dict[str, str]] = {}
    for record in records:
        bad = False
        try:
            examples = [e for seed in seeds for e in processor.expand(record, seed=seed)]
        except Exception as error:                              # a record the processor cannot even read
            counts[("expand_failed", "-")] += 1
            first.setdefault("expand_failed", {"id": str(record.get("id")), "detail": repr(error)})
            dropped.append(record)
            continue
        if not examples:
            counts[("no_examples", "-")] += 1
            first.setdefault("no_examples", {"id": str(record.get("id")), "detail": "no enabled task applies"})
            dropped.append(record)
            continue
        for example in examples:
            for problem in sft_problems(example, count_tokens=count_tokens, max_answer_tokens=max_answer_tokens):
                if problem.level != DROP:
                    continue
                bad = True
                counts[(problem.kind, example.get("task", "?"))] += 1
                first.setdefault(problem.kind, {"id": str(record.get("id")), "task": example.get("task", "?"),
                                                "path": problem.path, "detail": problem.detail})
        (dropped if bad else kept).append(record)
    report = {"records": len(records), "kept": len(kept), "dropped": len(dropped),
              "problems": [{"kind": k, "task": t, "examples": n} for (k, t), n in counts.most_common()],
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
    parser.add_argument("--report", type=Path, help="write the report (JSON) here; it is printed either way")
    args = parser.parse_args(argv)
    from ..processors import DatasetProcessor
    processor = DatasetProcessor(preset=args.preset, descriptions=args.descriptions)
    reports = [clean_split(args.root, split, processor, seeds=tuple(range(args.seeds)))
               for split in args.splits if (args.root / f"{split}.jsonl").exists()]
    text = json.dumps(reports, ensure_ascii=False, indent=2)
    if args.report:
        args.report.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 1 if any(r["dropped"] for r in reports) else 0


if __name__ == "__main__":
    sys.exit(main())
