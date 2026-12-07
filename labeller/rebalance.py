"""Makes the validation split able to measure what is read by looking: moves whole document types from train to val
until val holds enough documents with figures, signatures and stamps.

    python -m labeller.rebalance data/export/clean --exclude-languages de

The export splits by document type (`family_id`), and that is kept: a type moves completely or not at all, so val
still holds only types the model never trained on. A type is moved only when it is small (`--max-family`) and takes
at most half of what train has of any wanted kind. Documents in excluded languages do not count towards the targets.
`train.jsonl` and `val.jsonl` are rewritten in place; running it again moves nothing once the targets are met.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

TARGETS = {"figures": 30, "signature": 20, "stamp": 12}


def kinds(record: dict) -> set[str]:
    found = {e.get("type") for e in record.get("visual_elements") or []} & set(TARGETS)
    if record.get("figures"):
        found.add("figures")
    return found


def count(records: list[dict], excluded: set[str]) -> Counter:
    return Counter(k for r in records if r.get("language") not in excluded for k in kinds(r))


def rebalance(train: list[dict], val: list[dict], excluded: set[str] = frozenset(), targets: dict[str, int] = TARGETS,
              max_family: int = 30, max_share: float = 0.5) -> tuple[list[dict], list[dict], list[str]]:
    """(train, val, the document types moved)."""
    have, total = count(val, excluded), count(train, excluded)
    families: dict[str, list[dict]] = defaultdict(list)
    for record in train:
        families[record.get("family_id") or record["id"]].append(record)
    taken: Counter = Counter()
    moved: list[str] = []
    candidates = {name: group for name, group in families.items()
                  if len(group) <= max_family and name not in {r.get("family_id") for r in val}}
    while True:
        need = {k: targets[k] - have[k] for k in targets if have[k] < targets[k]}
        best, best_score = None, 0.0
        for name, group in candidates.items():
            gain = count(group, excluded)
            if any(taken[k] + gain[k] > max_share * total[k] for k in gain):
                continue
            score = sum(min(gain[k], need[k]) for k in need) / len(group)    # most wanted per document moved
            tie = hashlib.sha256(name.encode()).hexdigest()
            if score > best_score or (score == best_score and best and tie < best[1]):
                best, best_score = (name, tie), score
        if best is None:
            break
        group = candidates.pop(best[0])
        moved.append(best[0])
        gain = count(group, excluded)
        have += gain
        taken += gain
    names = set(moved)
    stays = [r for r in train if (r.get("family_id") or r["id"]) not in names]
    return stays, val + [r for r in train if (r.get("family_id") or r["id"]) in names], moved


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("export", help="the export folder with train.jsonl and val.jsonl")
    parser.add_argument("--exclude-languages", nargs="*", default=[])
    parser.add_argument("--max-family", type=int, default=30)
    args = parser.parse_args(argv)
    root, excluded = Path(args.export), set(args.exclude_languages)
    read = lambda name: [json.loads(line) for line in (root / name).read_text(encoding="utf-8").splitlines() if line.strip()]  # noqa: E731
    train, val = read("train.jsonl"), read("val.jsonl")
    before = count(val, excluded)
    new_train, new_val, moved = rebalance(train, val, excluded, max_family=args.max_family)
    for name, rows in (("train.jsonl", new_train), ("val.jsonl", new_val)):
        temporary = root / (name + ".tmp")
        temporary.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        temporary.replace(root / name)
    print(f"moved {len(moved)} document types ({len(train) - len(new_train)} documents) from train to val")
    for kind, target in TARGETS.items():
        print(f"  {kind:<10} val {before[kind]:>3} -> {count(new_val, excluded)[kind]:>3} (target {target}), "
              f"train {count(train, excluded)[kind]:>3} -> {count(new_train, excluded)[kind]:>3}")


if __name__ == "__main__":
    main()
