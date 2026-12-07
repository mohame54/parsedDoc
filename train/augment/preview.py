"""Look at what the `real` degradation does to your pages before training on it.

    python -m train.augment.preview data/pages                       # every scenario, 12 pages each
    python -m train.augment.preview data/pages --pages 40 --no-ocr   # timing and the contact sheet only

Writes an HTML contact sheet and prints, per scenario, the render time per page and the OCR recall: the share of the
words OCR reads on the clean page that it still reads on the degraded one (turned upright first). Low recall means a
label would ask for text that is no longer there. OCR is a proxy: look at the sheet as well.
"""
from __future__ import annotations

import argparse
import collections
import html
import random
import statistics
import time
from pathlib import Path
from typing import Callable

from PIL import Image

from corpus.images import load_page

from .degrade import LEVELS, degrade
from ..evaluation.show import image_data_url

SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp"}
SCENARIO_LEVELS = [name for name in LEVELS if name.startswith("real:")]


def recall(clean: str, degraded: str) -> float | None:
    """Share of the clean page's words (2+ characters) found in the degraded text. None when there are none."""
    want = collections.Counter(w for w in clean.lower().split() if len(w) > 1)
    if not want:
        return None
    got = collections.Counter(w for w in degraded.lower().split() if len(w) > 1)
    return sum((want & got).values()) / sum(want.values())


def upright_sheet(out: Image.Image, info: dict, size: tuple[int, int]) -> Image.Image:
    """The degraded page turned back, cut to the sheet: without this OCR reads a page lost in a large canvas of desk
    and turned corners, and scores the canvas rather than the damage. The sheet stays near the centre."""
    if info["upright"]:
        out = out.rotate(-info["upright"], expand=True, resample=Image.Resampling.BICUBIC, fillcolor=(255, 255, 255))
    width, height = min(out.width, round(size[0] * 1.04)), min(out.height, round(size[1] * 1.04))
    left, top = (out.width - width) // 2, (out.height - height) // 2
    return out.crop((left, top, left + width, top + height))


def preview(paths: list[Path], ocr_text: Callable[[Image.Image], str] | None, seed: int = 0) -> tuple[list[dict], str]:
    """One degraded copy of every page per scenario -> (summary rows, HTML page)."""
    clean_text: dict[Path, str] = {}
    rows, sections = [], []
    for level in SCENARIO_LEVELS:
        seconds, scores, cards = [], [], []
        for n, path in enumerate(paths):
            page = load_page(path)
            started = time.perf_counter()
            out, info = degrade(page, random.Random(f"{seed}:{level}:{n}"), level)
            seconds.append(time.perf_counter() - started)
            score = None
            if ocr_text is not None:
                if path not in clean_text:
                    clean_text[path] = ocr_text(page)
                score = recall(clean_text[path], ocr_text(upright_sheet(out, info, page.size)))
                if score is not None:
                    scores.append(score)
            names = ", ".join(step[1] for step in info["effects"]) or "turn only"
            note = f"turn {info['angle']}°; {names}" + ("" if score is None else f"; OCR recall {score:.2f}")
            cards.append(f'<figure><img src="{image_data_url(out, 700)}"><figcaption>{html.escape(note)}</figcaption></figure>')
        row = {"scenario": level.split(":")[1], "pages": len(paths), "mean_ms": 1000 * statistics.mean(seconds),
               "median_recall": statistics.median(scores) if scores else None,
               "low_recall": sum(s < 0.6 for s in scores), "scored": len(scores)}
        rows.append(row)
        sections.append(f"<h2>{row['scenario']}</h2><div class=grid>{''.join(cards)}</div>")
    page = ("<!doctype html><meta charset=utf-8><title>degradation preview</title><style>body{font-family:sans-serif}"
            ".grid{display:flex;flex-wrap:wrap;gap:12px}figure{width:340px;margin:0}img{max-width:100%;max-height:440px}"
            f"figcaption{{font-size:12px}}</style><pre>{html.escape(table(rows))}</pre>{''.join(sections)}")
    return rows, page


def table(rows: list[dict]) -> str:
    out = [f"{'scenario':<10} {'ms/page':>8} {'median recall':>14} {'recall<0.6':>11}"]
    for row in rows:
        median = "-" if row["median_recall"] is None else f"{row['median_recall']:.2f}"
        out.append(f"{row['scenario']:<10} {row['mean_ms']:>8.0f} {median:>14} {row['low_recall']:>5}/{row['scored']}")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", help="a folder of page images (searched recursively)")
    parser.add_argument("--pages", type=int, default=12)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-ocr", action="store_true")
    parser.add_argument("--out", default="degradation_preview.html")
    args = parser.parse_args(argv)
    paths = sorted(p for p in Path(args.folder).rglob("*") if p.suffix.lower() in SUFFIXES)
    if not paths:
        raise SystemExit(f"no page images in {args.folder}")
    paths = random.Random(args.seed).sample(paths, min(args.pages, len(paths)))
    ocr_text = None
    if not args.no_ocr:
        from ..rl.data import rapidocr_text
        ocr_text = rapidocr_text
    rows, page = preview(paths, ocr_text, args.seed)
    Path(args.out).write_text(page, encoding="utf-8")
    print(table(rows))
    print(f"contact sheet: {args.out}")


if __name__ == "__main__":
    main()
