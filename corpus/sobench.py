"""SO-Bench (apple-aiml-research/ml-sobench) as extra `extract_to_schema` data.

    python -m corpus.sobench --out data/export/clean --repo data/ml-sobench --clone --download
    python -m corpus.sobench --out data/export/clean --repo data/ml-sobench --raw-dir data/sobench_raw     # images already there

Each SO-Bench instance is an image, a ready JSON Schema, a user intent and the gold JSON answer. They become records
with a `prebuilt` block ({schema, answer, intent}) that `train.examples.derive` turns into one example: the intent is the
prompt, then `JSON Schema:` and the schema, and the answer is the gold JSON. The records have no fields, so no other task
is derived from them.

  * a gold answer that does not validate against its own schema is dropped (all 1751 of the released labels do);
  * so is an instance whose image is missing or unreadable, or whose schema + answer is too long to train on;
  * the split is by IMAGE (a hash of its path): the same image is never in both train and val (`--val-share`, 0.18);
  * `repeat` (train only) gives each of the four domains (documents, charts, UI screens, natural images) about the same
    share of draws; `--balance off` turns it off, `--max-share` caps SO-Bench's share of the training records;
  * `--own-repeat N` draws the export's OWN training records N times each, which lowers SO-Bench's share without
    leaving any of it out (val is not touched);
  * appended to `<out>/train.jsonl` and `<out>/val.jsonl` AFTER `labeller.rebalance` (which moves whole families
    between splits); earlier `sobench:` records are replaced, so running it again is safe.

Licence: the labels are CC BY-NC-ND 4.0 (Apple); each source dataset has its own terms for its images.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
import traceback
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image

from corpus.images import upright_rgb

ID_PREFIX = "sobench:"
IMAGE_DIR = "sobench_images"           # next to the export's jsonl files, so a record's image is `<root>/<IMAGE_DIR>/<name>`
MAX_SIDE = 3072                        # a longer side is scaled down (RICO and ScreenSpot screens can be 4K)
MAX_CHARS = 24000                      # schema + answer longer than this does not fit max_length 8192 with the image
VAL_SHARE = 0.18
MAX_REPEAT = 4
REPO_URL = "https://github.com/apple-aiml-research/ml-sobench.git"

DOMAIN_OF = {"omnidocbench": "document", "docvqa": "document", "infographicvqa": "document",
             "chartqapro": "chart", "chartmuseum": "chart", "vistext": "chart",
             "webui": "ui", "rico": "ui", "screenspotpro": "ui", "hiertext": "natural_image"}
DOCUMENT_TYPE = {"document": "document", "chart": "chart", "ui": "ui_screen", "natural_image": "natural_image"}


def dataset_of(name: str) -> str:
    """`rico_40185` -> `rico` (the label file's stem starts with its source dataset)."""
    return name.split("_", 1)[0]


def split_of(image_url: str, val_share: float = VAL_SHARE) -> str:
    """`train` or `val` from a hash of the image path: stable, and every instance of one image goes the same way."""
    share = int(hashlib.sha256(image_url.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "val" if share < val_share else "train"


def read_labels(labels: Path) -> list[tuple[str, dict]]:
    """[(stem, label)] from a folder of label JSON files (a `labels.zip` is unpacked by `labels_dir`)."""
    out = []
    for path in sorted(labels.rglob("*.json")):
        if "__MACOSX" in path.parts:
            continue
        out.append((path.stem, json.loads(path.read_text(encoding="utf-8"))))
    return out


def labels_dir(repo: Path, scratch: Path) -> Path:
    """The folder of labels in a clone of the repo (its `data/labels.zip` is unpacked into `scratch`)."""
    archive = repo / "data" / "labels.zip"
    if archive.is_file():
        with zipfile.ZipFile(archive) as z:
            z.extractall(scratch)
        return scratch
    if (repo / "data" / "labels").is_dir():
        return repo / "data" / "labels"
    raise FileNotFoundError(f"no labels in {repo}: expected data/labels.zip")


def _as_json(value: Any) -> Any:
    return json.loads(value) if isinstance(value, str) else value


MAX_GROWTH = 1.5            # inlining may make a schema at most this much longer (plus a little slack)


def inline_refs(schema: dict) -> tuple[dict, bool]:
    """(schema with its local `#/$defs/x` / `#/definitions/x` references written out, whether it is complete).
    The extended answer format puts a confidence on every leaf; it cannot see inside a `$ref`, so a referenced object
    would get one confidence for all of it. A reference to itself (a cycle) or to something not in the schema is left
    as it is and the result is marked incomplete."""
    defs = {**(schema.get("definitions") or {}), **(schema.get("$defs") or {})}
    complete = True

    def walk(node: Any, stack: tuple[str, ...]) -> Any:
        nonlocal complete
        if isinstance(node, list):
            return [walk(item, stack) for item in node]
        if not isinstance(node, dict):
            return node
        ref = node.get("$ref")
        if isinstance(ref, str) and ref.startswith(("#/$defs/", "#/definitions/")):
            name = ref.rsplit("/", 1)[-1]
            if name in stack or name not in defs:
                complete = False
                return node
            body = walk(copy.deepcopy(defs[name]), stack + (name,))
            extra = {k: walk(v, stack) for k, v in node.items() if k != "$ref"}
            return {**body, **extra} if isinstance(body, dict) else body
        return {k: walk(v, stack) for k, v in node.items() if k not in ("$defs", "definitions")}

    out = walk(copy.deepcopy(schema), ())
    return out, complete


def with_refs_inlined(schema: dict, answer: Any) -> dict:
    """The schema with its references written out, when that is safe: complete, the gold answer still validates, and
    not much longer. Otherwise the schema as it was (its referenced objects then get one confidence each)."""
    from train.evaluation.scoring import schema_errors

    if "$ref" not in json.dumps(schema):
        return schema
    inlined, complete = inline_refs(schema)
    if not complete or len(json.dumps(inlined)) > MAX_GROWTH * len(json.dumps(schema)) + 500:
        return schema
    return inlined if schema_errors(answer, inlined) == 0 else schema


_INDEX: dict[Path, dict[str, list[Path]]] = {}


def locate(raw_dir: Path, image_url: str) -> Path:
    """Where the image of a label is. The label names `data/<dataset>/images/<file>`; the repo's download.py can leave
    a file one folder deeper (HierText: it moves its `test/` folder INTO `images/`). When the named path is not
    there, the dataset's folder is searched once by file name, and a name that occurs more than once is matched by its
    trailing path."""
    named = raw_dir / image_url
    if named.exists():
        return named
    parts = Path(image_url).parts
    folder = raw_dir / "data" / parts[1] if len(parts) > 2 and parts[0] == "data" else raw_dir
    if folder not in _INDEX:
        index: dict[str, list[Path]] = {}
        if folder.is_dir():
            for path in folder.rglob("*"):
                if path.is_file():
                    index.setdefault(path.name, []).append(path)
        _INDEX[folder] = index
    found = _INDEX[folder].get(Path(image_url).name, [])
    tail = "/".join(parts[3:]) if len(parts) > 3 else Path(image_url).name
    return next((p for p in found if p.as_posix().endswith(tail)), found[0] if found else named)


def convert(stem: str, label: dict, raw_dir: Path, out_dir: Path, max_chars: int = MAX_CHARS,
            write_image: bool = True) -> tuple[dict | None, str | None]:
    """(record, None), or (None, why it was left out). Writes the image to `out_dir/IMAGE_DIR`."""
    from train.evaluation.scoring import schema_errors            # imported here: this module also runs where only labels are read

    try:
        schema, answer = _as_json(label["schema_json"]), _as_json(label["structured_output"])
        intent, image_url = str(label["user_intent"]).strip(), str(label["image_url"])
    except (KeyError, ValueError, TypeError):
        return None, "unreadable_label"
    if not intent or not isinstance(schema, dict):
        return None, "unreadable_label"
    errors = schema_errors(answer, schema)
    if errors is None:
        return None, "schema_unreadable"
    if errors:
        return None, "answer_breaks_schema"
    schema = with_refs_inlined(schema, answer)
    if len(json.dumps(schema)) + len(json.dumps(answer)) > max_chars:
        return None, "too_long"
    dataset = dataset_of(stem)
    domain = DOMAIN_OF.get(dataset)
    if domain is None:
        return None, "unknown_dataset"
    source = locate(raw_dir, image_url) if write_image else raw_dir / image_url
    name = f"{stem}.jpg"
    if write_image and not (out_dir / IMAGE_DIR / name).is_file():          # a rerun reuses the images already written
        try:
            with Image.open(source) as opened:
                image = upright_rgb(opened)
                if max(image.size) > MAX_SIDE:
                    image.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
                (out_dir / IMAGE_DIR).mkdir(parents=True, exist_ok=True)
                image.save(out_dir / IMAGE_DIR / name, "JPEG", quality=95)
        except (OSError, ValueError):
            return None, "image_missing_or_unreadable"
    record = {
        "id": f"{ID_PREFIX}{stem}", "source": "sobench", "images": [f"{IMAGE_DIR}/{name}"], "page_count": 1,
        "language": "en", "document_type": DOCUMENT_TYPE[domain], "family_id": f"sobench:{dataset}",
        "fields": [], "text": [], "tables": [], "figures": [], "visual_elements": [], "relationships": [], "qa": [],
        "meta": {"category": domain, "dataset": dataset, "image_url": image_url,
                 "license": "labels CC-BY-NC-ND-4.0 (Apple); images per the source dataset",
                 "source_url": "https://github.com/apple-aiml-research/ml-sobench"},
        "prebuilt": {"schema": schema, "answer": answer, "intent": intent,
                     "evaluation_labels": label.get("evaluation_labels")},
    }
    return record, None


def domain_repeats(counts: dict[str, int], cap: int = MAX_REPEAT) -> dict[str, int]:
    """Integer repeats that bring every domain to about the size of the largest one (never below 1, at most `cap`)."""
    top = max(counts.values(), default=0)
    return {domain: max(1, min(cap, round(top / n))) for domain, n in counts.items() if n}


def cap_share(records: list[dict], own: int, max_share: float | None) -> list[dict]:
    """At most `max_share` of all training records are SO-Bench: keeps those whose id hashes lowest (reproducible)."""
    if not max_share or max_share >= 1:
        return records
    allowed = int(own * max_share / (1 - max_share))
    key = lambda r: hashlib.sha256(r["id"].encode()).hexdigest()               # noqa: E731
    return sorted(records, key=key)[:allowed] if len(records) > allowed else records


def merge(existing: list[dict], new: list[dict]) -> list[dict]:
    """The export's records without earlier SO-Bench ones, then the new ones."""
    return [r for r in existing if not str(r.get("id", "")).startswith(ID_PREFIX)] + new


def _read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    tmp.replace(path)


# The repo's download.py, one function per source, and the folder each leaves its images in (under `data/`).
DOWNLOAD_STEPS = [
    ("hiertext", "process_hiertext"), ("rico", "process_rico"), ("omnidocbench", "process_omnidocbench"),
    ("docvqa + infographicvqa", "process_docvqa_infographicvqa"),
    ("chartmuseum + chartqapro", "process_chartmuseum_chartqapro"), ("vistext", "process_vistext"),
    ("screenspotpro", "process_screenspotpro"), ("webui", "process_webui"),
]


def download(repo: Path, raw_dir: Path, steps: list[tuple[str, str]] | None = None) -> dict[str, str]:
    """Runs the repo's download functions into `raw_dir/data`, one source at a time. `{source: "ok" | the error}`.
    Its own `__main__` passes the relative path `data/`, and its HierText step then runs `tar` on a relative path from
    inside the target folder, which does not exist there; an absolute folder works for every step. A source that fails
    does not stop the others: its images are missing, and `build` counts them (and stops when there are too many)."""
    spec = importlib.util.spec_from_file_location("sobench_download", repo / "download.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    data = (raw_dir / "data").resolve()
    data.mkdir(parents=True, exist_ok=True)
    result: dict[str, str] = {}
    for name, function in steps or DOWNLOAD_STEPS:
        print(f"[sobench] downloading {name} ...", flush=True)
        try:
            getattr(module, function)(str(data))
            result[name] = "ok"
        except Exception as error:                                  # one source failing must not lose the others
            traceback.print_exc()
            result[name] = f"{type(error).__name__}: {error}"[:300]
    return result


def build(labels: list[tuple[str, dict]], raw_dir: Path, out_dir: Path, *, val_share: float = VAL_SHARE,
          max_chars: int = MAX_CHARS, balance: bool = True, max_share: float | None = None,
          limit: int | None = None, max_missing_share: float = 0.25, own_repeat: int = 1) -> dict[str, Any]:
    """Converts the labels, appends the records to `out_dir/{train,val}.jsonl` and returns the report. Stops before
    writing anything when more than `max_missing_share` of the instances have no readable image (a download that
    failed): training on what is left would be a different, smaller dataset than the report says."""
    if limit:
        labels = labels[:limit]
    left_out: Counter = Counter()
    by_split: dict[str, list[dict]] = {"train": [], "val": []}
    for stem, label in labels:
        record, why = convert(stem, label, raw_dir, out_dir, max_chars)
        if record is None:
            left_out[why] += 1
            continue
        by_split[split_of(record["meta"]["image_url"], val_share)].append(record)
    missing = left_out["image_missing_or_unreadable"]
    if labels and missing / len(labels) > max_missing_share:
        raise RuntimeError(f"{missing} of {len(labels)} instances have no readable image (a download failed?): nothing "
                           f"was written. Other reasons left out: { {k: v for k, v in left_out.items() if 'image' not in k} }")
    existing = {split: _read_jsonl(out_dir / f"{split}.jsonl") for split in by_split}
    own = [r for r in existing["train"] if not str(r.get("id", "")).startswith(ID_PREFIX)]
    for record in own:                      # set or removed every time, so a rerun with another value replaces it
        record.pop("repeat", None)
        if own_repeat > 1:
            record["repeat"] = own_repeat
    own_train = len(own)
    by_split["train"] = cap_share(by_split["train"], own_train, max_share)
    counts = Counter(r["meta"]["category"] for r in by_split["train"])
    repeats = domain_repeats(dict(counts)) if balance else {}
    for record in by_split["train"]:
        record["repeat"] = repeats.get(record["meta"]["category"], 1)
    for split, records in by_split.items():
        _write_jsonl(out_dir / f"{split}.jsonl", merge(existing[split], records))
    draws = sum(r["repeat"] for r in by_split["train"])
    report = {"labels": len(labels), "left_out": dict(left_out),
              "train": dict(counts), "val": dict(Counter(r["meta"]["category"] for r in by_split["val"])),
              "repeat": repeats, "own_train_records": own_train, "own_repeat": max(1, own_repeat),
              "sobench_share_of_train_draws": round(draws / max(1, draws + own_train * max(1, own_repeat)), 3)}
    (out_dir / "sobench_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, required=True, help="the clean export folder (has train.jsonl, val.jsonl)")
    parser.add_argument("--repo", type=Path, default=Path("data/ml-sobench"), help="a clone of ml-sobench")
    parser.add_argument("--clone", action="store_true", help="git clone the repo when --repo is missing")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/sobench_raw"),
                        help="folder that holds `data/<dataset>/images/...` (what the repo's download.py writes)")
    parser.add_argument("--download", action="store_true",
                        help="run the repo's download.py in --raw-dir first (large: needs aws, wget, unzip, tar)")
    parser.add_argument("--val-share", type=float, default=VAL_SHARE)
    parser.add_argument("--max-chars", type=int, default=MAX_CHARS)
    parser.add_argument("--balance", choices=["on", "off"], default="on")
    parser.add_argument("--max-share", type=float, default=None, help="cap on SO-Bench's share of the training records")
    parser.add_argument("--own-repeat", type=int, default=1, help="draw the export's own training records this many times")
    parser.add_argument("--limit", type=int, default=None, help="only the first N labels (a trial run)")
    args = parser.parse_args(argv)
    if not args.repo.is_dir():
        if not args.clone:
            parser.error(f"{args.repo} not found (use --clone to fetch {REPO_URL})")
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(args.repo)], check=True)
    downloads: dict[str, str] = {}
    if args.download:
        downloads = download(args.repo, args.raw_dir)
        print(json.dumps(downloads, indent=2))
    with tempfile.TemporaryDirectory() as scratch:
        labels = read_labels(labels_dir(args.repo, Path(scratch)))
        report = build(labels, args.raw_dir, args.out, val_share=args.val_share, max_chars=args.max_chars,
                       balance=args.balance == "on", max_share=args.max_share, limit=args.limit,
                       own_repeat=args.own_repeat)
    report["download"] = downloads
    (args.out / "sobench_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
