"""Builds RL examples from a labelled document: the page is partly made unreadable on purpose, then rotated and
degraded, and every reference field gets a state the reward uses (see train/rl/reward.py).

With level "real" the page is degraded as phone photos, scans, faxes, forwarded images and screen photos are; no
stamps or pen strokes are added (they would write over values), and OCR reads the sheet turned back and cut out of its
background. Fields the effects themselves take away become `partial`.

Order matters: masks are drawn on the ORIGINAL page (so their boxes need no mapping), then the page is turned and
degraded (train/augment/degrade.py), then the result is OCR'd again. A field whose value is still readable anywhere on the
final page is `answerable`, not unreadable: the model must not be punished for reading a value that is there.

    example = build_example(base, rng, ocr_lines=lines_fn, ocr_text=text_fn, eligible=paths)

    base: {"id", "prompt" (with the plain JSON Schema), "label" (the plain reference JSON), "images": [PIL pages]}
    ocr_lines(image) -> [{"text", "box_px": [x0, y0, x1, y1]}]   (RapidOCR; injected so tests need no model)
    ocr_text(image)  -> str                                       (the same OCR, joined; for the readability re-check)

OCR makes mistakes, and a wrong "unreadable" label punishes a correct answer, so every decision that rests on OCR is
guarded: a value is only masked where OCR finds it exactly once (whole tokens, never inside a longer one), the search
uses what is printed (`raw_value`), "still readable" is checked on the masked page before AND after it is turned and
degraded with a forgiving match, and the unmasked fields serve as controls: when OCR cannot read most of those on the
final page, its "not found" means nothing and the unreadable labels of that example become `partial` (no penalty).
"""
from __future__ import annotations

import collections
import difflib
import json
import random
import re
import statistics
from typing import Any, Callable

from PIL import Image, ImageDraw, ImageFilter

from ..augment.degrade import (MARKS, SEVERITIES, damage, plan_example, render, upright_sheet, upright_turn,
                               without_effects)
from ..evaluation.scoring import (flatten, flatten_raw, fold, is_null, parse_number, record_labels, schema_from_prompt,
                                  squash)
from ..examples.answer_format import build_prompt, sample_spec, schema_field_names, wrap_answer, wrap_schema

# mild / medium / severe are the compression and re-saving damage of train/augment/degrade.py; the rest hide the box outright.
MASKS = ("mild", "medium", "severe", "noise", "bar", "stain")
MASK_WEIGHTS = (0.30, 0.25, 0.20, 0.25 / 3, 0.25 / 3, 0.25 / 3)
# what the field should be after the mask, if OCR agrees (see step 3 of build_example)
MASK_STATE = {"mild": "answerable", "medium": "partial", "severe": "must_abstain", "noise": "must_abstain",
              "bar": "must_abstain", "stain": "must_abstain"}
MASK_TAG = {"mild": "blurry", "medium": "blurry", "severe": "blurry", "noise": "noisy", "bar": "occluded",
            "stain": "occluded"}                      # used only on fields that do not end up answerable
PAGE_DAMAGE_P = 0.25           # share of examples whose whole page is damaged (when pages are degraded at all)
PAGE_SEVERITIES = ("mild", "medium")      # never severe: nothing on such a page could be asked for
TARGET_FRACTION = 0.3          # share of the localised fields that get masked on an example
MIN_VALUE_LENGTH = 3           # shorter values are too easy to find again by accident, so they are not masked
DECOYS = (1, 2)                # decoy masks per page: they carry no target, so a mask alone is not a signal
MIN_CONTROLS = 2               # unmasked, localised fields needed to judge how well OCR reads the final page
MIN_RECALL = 0.6               # share of those controls OCR must still read, else its "not found" is not trusted
NEAR_RATIO = 0.85              # similarity at which a value counts as still readable although OCR garbled a character
NEAR_MIN_LENGTH = 5            # shorter values are matched exactly only
CHECKBOX = re.compile(r"^\s*[☑☐□☒✓✔■▢]")      # a ticked / empty box in front of an option: the others on the page give it away
DERIVE_MIN = 10.0              # a number below this is too easy to hit as a sum by accident to call it derivable
DERIVE_TOLERANCE = 0.006       # of a sum of printed amounts (cents)
DERIVE_MAX_NUMBERS = 60        # visible numbers searched for a sum (the search is over pairs and triples)


def _box(box: list[float]) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    return max(0, x0), max(0, y0), max(x0 + 1, x1), max(y0 + 1, y1)


def _blend_edges(damaged: Image.Image, original: Image.Image) -> Image.Image:
    """Fades the damage in over the outermost pixels, so the region does not end in a sharp rectangle."""
    w, h = damaged.size
    edge = max(1, min(w, h) // 12)
    alpha = Image.new("L", (w, h), 0)
    ImageDraw.Draw(alpha).rectangle((edge, edge, w - 1 - edge, h - 1 - edge), fill=255)
    return Image.composite(damaged, original, alpha.filter(ImageFilter.GaussianBlur(radius=edge / 2)))


def mask_region(image: Image.Image, box: list[float], kind: str, rng: random.Random) -> Image.Image:
    """Damages or hides the box in the given way, and leaves every other pixel alone."""
    if kind not in MASKS:
        raise ValueError(f"unknown mask {kind!r}")
    out = image.convert("RGB").copy()
    x0, y0, x1, y1 = _box(box)
    region = out.crop((x0, y0, x1, y1))
    if kind in SEVERITIES:                                      # the box's short side is the height of its text
        region = _blend_edges(damage(region, rng, kind, min(region.size)), region)
    elif kind == "noise":
        import numpy as np
        gen = np.random.default_rng(rng.getrandbits(32))
        arr = np.asarray(region, dtype=np.float32) + gen.normal(0, 70, size=(region.height, region.width, 3))
        region = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    elif kind == "bar":
        region = Image.new("RGB", region.size, (0, 0, 0))
    else:                                                      # stain: a grey ink blot, not a box, so not a giveaway
        draw = ImageDraw.Draw(region)
        w, h = region.size
        shade = rng.randint(90, 150)
        draw.ellipse((0, 0, w - 1, h - 1), fill=(shade, shade, shade))
    out.paste(region, (x0, y0))
    return out


OCR_MODELS = ("tiny", "small", "medium")      # PP-OCRv6 sizes: faster and rougher ... slower and more accurate
_ENGINE = None
_ENGINE_PARAMS: dict[str, Any] = {}


def configure_ocr(model: str = "small", device: str = "cpu", threads: int | None = None, device_id: int = 0) -> None:
    """The settings of the OCR engine `rapidocr_lines` uses (it is built on the next call). `device="cuda"` needs
    the onnxruntime-gpu package; `threads` limits each engine's CPU threads, for several builder processes."""
    global _ENGINE, _ENGINE_PARAMS
    if model not in OCR_MODELS:
        raise ValueError(f"unknown OCR model {model!r}; known: {', '.join(OCR_MODELS)}")
    params: dict[str, Any] = {}
    if model != "small":                                    # `small` is RapidOCR's own default
        from rapidocr.utils.typings import ModelType
        params.update({"Det.model_type": ModelType(model), "Rec.model_type": ModelType(model)})
    if threads:
        params.update({"EngineConfig.onnxruntime.intra_op_num_threads": threads,
                       "EngineConfig.onnxruntime.inter_op_num_threads": 1})
    if device == "cuda":
        require_cuda_ocr()
        params.update({"EngineConfig.onnxruntime.use_cuda": True,
                       "EngineConfig.onnxruntime.cuda_ep_cfg.device_id": device_id})
    _ENGINE, _ENGINE_PARAMS = None, params


def require_cuda_ocr() -> None:
    """Fails when onnxruntime cannot use the GPU, instead of silently running the OCR on the CPU."""
    import onnxruntime
    if hasattr(onnxruntime, "preload_dlls"):                # the CUDA libraries that ship with torch
        import torch  # noqa: F401
        onnxruntime.preload_dlls()
    if "CUDAExecutionProvider" not in onnxruntime.get_available_providers():
        raise RuntimeError("--ocr-device cuda needs onnxruntime-gpu: uninstall onnxruntime, then install "
                           "onnxruntime-gpu")


def _engine():
    global _ENGINE
    if _ENGINE is None:
        from rapidocr import RapidOCR
        _ENGINE = RapidOCR(params=_ENGINE_PARAMS or None)
    return _ENGINE


def fetch_ocr_models(model: str = "small") -> None:
    """Downloads the model files if they are missing. Call it once before starting several builder processes:
    processes downloading the same file at the same time corrupt it."""
    configure_ocr(model)
    # RapidOCR loads (and downloads) a model only when it first needs it, so read a page with text on it
    page = Image.new("RGB", (160, 40), (255, 255, 255))
    ImageDraw.Draw(page).text((8, 12), "Invoice 12345", fill=(0, 0, 0))
    rapidocr_lines(page.resize((640, 160), Image.Resampling.NEAREST))
    configure_ocr(model)                                     # drop the engine; each process builds its own


def rapidocr_lines(image: Image.Image) -> list[dict[str, Any]]:
    """OCR lines with pixel boxes from RapidOCR (already a dependency; the models ship with the package, so it runs
    offline). The polygon is reduced to its enclosing box, which is what the masks need."""
    result = _engine()(image.convert("RGB"))
    if not result or result.txts is None:
        return []
    lines = []
    for text, polygon in zip(result.txts, result.boxes):
        xs, ys = [float(pt[0]) for pt in polygon], [float(pt[1]) for pt in polygon]
        lines.append({"text": text, "box_px": [min(xs), min(ys), max(xs), max(ys)]})
    return lines


def rapidocr_text(image: Image.Image) -> str:
    return " ".join(line["text"] for line in rapidocr_lines(image))


def _tokens(text: Any) -> list[str]:
    return re.findall(r"\w+", fold(text))


def _runs(tokens: list[str], needle: str, line_text: str) -> int:
    """How many times the value is in this line: once when the line is exactly the value, else once per run of its
    word tokens in the line's tokens (so `100` is not in `1100` and `2024` is not in `12024`)."""
    if squash(line_text) == needle:
        return 1
    line, n = _tokens(line_text), len(tokens)
    return sum(1 for k in range(len(line) - n + 1) if line[k:k + n] == tokens) if n else 0


def localise(leaves: dict[str, Any], lines: list[dict[str, Any]],
             stats: collections.Counter | None = None) -> dict[str, list[float]]:
    """Box of every value that OCR finds in exactly one place. A value found more than once (in several lines or
    twice in one) is left out: masking one copy would leave the other readable. So are values OCR did not read as
    written, null ones and very short ones."""
    stats = collections.Counter() if stats is None else stats
    found: dict[str, list[float]] = {}
    for path, value in leaves.items():
        if is_null(value) or len(squash(value)) < MIN_VALUE_LENGTH:
            continue
        needle, tokens = squash(value), _tokens(value)
        counts = [(line, _runs(tokens, needle, line.get("text", ""))) for line in lines]
        hits = [line for line, n in counts if n]
        if not hits:
            stats["not_found"] += 1
        elif len(hits) > 1 or sum(n for _, n in counts) > 1:
            stats["ambiguous"] += 1
        else:
            found[path] = list(hits[0]["box_px"])
            stats["localised"] += 1
    return found


def _near(needle: str, windows: list[str]) -> bool:
    for window in windows:
        matcher = difflib.SequenceMatcher(None, needle, window)
        if matcher.real_quick_ratio() >= NEAR_RATIO and matcher.quick_ratio() >= NEAR_RATIO \
                and matcher.ratio() >= NEAR_RATIO:
            return True
    return False


MAX_READ_TOKENS = 6000         # tokens of one OCR text searched by `still_readable` (a page, generously)


def still_readable(value: Any, texts: list[str], near: bool = True) -> bool:
    """Is the value on the page, in any of these OCR texts? Matched on whole words: the value's words in a row, or
    a run of the text's words that joins to the same characters (OCR splitting `2,500.00` into `2,500. 00`, or
    joining two words). From `NEAR_MIN_LENGTH` characters such a run may also differ by a garbled character
    (NEAR_RATIO). A value is never found INSIDE a longer word: on the squashed page text, a hidden `2500` was
    "readable" in a visible `12500`, a hidden `125` in `12,625.00`, a hidden `Acme` in `Acmetech`, and the field
    was labelled answerable although nothing on the page showed it. `near=False` asks for the exact characters."""
    needle, tokens = squash(value), _tokens(value)
    if not needle:
        return False
    n = len(tokens)
    for text in texts:
        line = _tokens(text)[:MAX_READ_TOKENS]
        if n and any(line[k:k + n] == tokens for k in range(len(line) - n + 1)):
            return True
        windows = ["".join(line[k:k + size]) for size in range(max(1, n - 1), n + 2)
                   for k in range(len(line) - size + 1)]
        if needle in windows:
            return True
        # a garbled character is only forgiven in a run of exactly the value's words: joining the digits of
        # neighbouring numbers (`0 12 5` -> `0125`) made a hidden `1012.5` "nearly" readable
        same = ["".join(line[k:k + n]) for k in range(len(line) - n + 1)]
        if near and len(needle) >= NEAR_MIN_LENGTH and \
                _near(needle, [w for w in same if abs(len(w) - len(needle)) <= 2]):
            return True
    return False


def printed(value: Any) -> str:
    """A reference value as a page prints it, for the OCR search: a whole-number float is `5915`, not `5915.0`
    (`typed_value` now writes every number as a float, and `5915.0` is never found on a page that says `5915`)."""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return "" if value is None else str(value)


def visible_numbers(texts: list[str]) -> list[float]:
    """The distinct numbers OCR reads on the page, for the "could it be worked out" check."""
    found: dict[float, None] = {}
    for text in texts:
        for token in re.findall(r"\(?[$€£]?\d[\d.,]*\d\)?|\d", text):
            number = parse_number(token)
            if number is not None and number > 0:
                found[round(number, 4)] = None
    return list(found)[:DERIVE_MAX_NUMBERS]


def inferable(value: Any, texts: list[str]) -> bool:
    """Could a careful reader work this hidden value out from what is still visible? Two kinds:
    - a number that is the sum of two or three printed numbers, or the difference of two (a subtotal or a total hidden
      next to its parts, a tax it implies): checked only from DERIVE_MIN up, small ones match by chance;
    - an option marked with a box (a tick or an empty square): the other options on the page leave it no other choice.
    Such a field cannot be called unreadable: answering it is reasoning, not guessing, so it is `partial` (a guess is
    allowed and its confidence is rewarded) and not `must_abstain` (null is always best)."""
    if CHECKBOX.match(str(value)):
        return True
    target = parse_number(value)
    if target is None or abs(target) < DERIVE_MIN:
        return False
    numbers = [n for n in visible_numbers(texts) if abs(n - target) > DERIVE_TOLERANCE]
    close = lambda x: abs(x - target) <= DERIVE_TOLERANCE                      # noqa: E731
    for i, a in enumerate(numbers):
        for j in range(i + 1, len(numbers)):
            b = numbers[j]
            if close(a + b) or close(abs(a - b)):
                return True
            if a + b < target:                                                  # a third part, only when it can fit
                if any(close(a + b + c) for c in numbers[j + 1:]):
                    return True
    return False


def _decoys(size: tuple[int, int], taken: list[list[float]], rng: random.Random) -> list[list[float]]:
    width, height = size
    boxes = []
    for _ in range(rng.choice(DECOYS)):
        for _attempt in range(20):
            w = rng.randint(max(4, width // 12), max(5, width // 4))
            h = rng.randint(max(4, height // 40), max(5, height // 12))
            x0, y0 = rng.randint(0, max(0, width - w)), rng.randint(0, max(0, height - h))
            box = [x0, y0, x0 + w, y0 + h]
            if all(box[2] <= t[0] or box[0] >= t[2] or box[3] <= t[1] or box[1] >= t[3] for t in taken):
                boxes.append(box)
                taken = taken + [box]
                break
    return boxes


def null_paths(node: Any, paths: set[str], prefix: str = "") -> Any:
    """`node` with the leaves at `paths` set to null (paths as `flatten` builds them)."""
    if isinstance(node, dict):
        return {k: null_paths(v, paths, f"{prefix}.{k}" if prefix else str(k)) for k, v in node.items()}
    if isinstance(node, list):
        return [null_paths(v, paths, f"{prefix}[{label}]") for label, v in zip(record_labels(node), node)]
    return None if prefix in paths else node


def best_label(reference: Any, schema: dict | None, spec: Any, states: dict[str, str], tags: dict[str, str],
               upright: float | None) -> str:
    """The label of an RL example: the answer the reward is built to teach, so anything trained on the label learns
    what the reward pays for. Null (low confidence, its reason tag) on the fields the page makes unreadable, a
    medium confidence on the hard-to-read ones (an honest "unsure", not the 100% only a reader who knows the answer
    could give), every other value sure. The old label gave the true value, sure, on unreadable fields too: the
    opposite of the reward, which pays most for null there."""
    unreadable = {p for p, s in states.items() if s == "must_abstain"}
    values = null_paths(reference, unreadable)
    if schema is None:
        return json.dumps(values, ensure_ascii=False)
    reasons = {p: tags[p] for p in tags if states.get(p) != "answerable"}
    unsure = {p for p, s in states.items() if s == "partial"}
    return wrap_answer(values, schema, spec, upright=upright, reasons=reasons, unsure=unsure)


def _pick_mask(rng: random.Random) -> str:
    return rng.choices(MASKS, weights=MASK_WEIGHTS)[0]


def build_example(base: dict[str, Any], rng: random.Random, ocr_lines: Callable[[Image.Image], list[dict]],
                  ocr_text: Callable[[Image.Image], str], level: str = "strong", p_degrade: float = 1.0,
                  eligible: set[str] | dict[str, str] | None = None, p_clean: float = 0.25,
                  stats: collections.Counter | None = None, p_page: float | None = None) -> dict[str, Any]:
    """One RL example. `eligible` limits the fields that may be masked (e.g. the extracted, high-confidence ones); as
    a dict {path: text as printed on the page} the printed text is what OCR is searched for. `stats` counts what the
    OCR guards did (localised / ambiguous / flipped back to readable / downgraded because OCR was blind).
    `p_clean` is the chance that no field is masked at all (the page may still be turned and degraded): without such
    examples nearly every example holds an unreadable field and "abstain" looks safer than it is.
    `p_page` (default PAGE_DAMAGE_P) is the chance that the whole page is also resized and re-saved (mild or medium);
    it applies only when pages are degraded at all (`p_degrade` > 0 and `level` not "off").
    Returns the prompt and label for the RL format and the metadata the reward needs."""
    if len(base["images"]) != 1:
        raise ValueError("RL v1 takes single-page examples (rotate and mask one page); filter the others out")
    schema = schema_from_prompt(base["prompt"])
    reference = json.loads(base["label"])
    leaves = {p: v for p, v in flatten(reference).items()}
    pages = [img.convert("RGB") for img in base["images"]]
    lines = ocr_lines(pages[0])
    stats = collections.Counter() if stats is None else stats
    stats["examples"] += 1

    # 1. choose and mask on the original pages
    candidates = [p for p in leaves if (eligible is None or p in eligible)]
    printed_text = eligible if isinstance(eligible, dict) else {}
    raw = flatten_raw(reference)
    needles = {p: (printed_text.get(p) or printed(raw[p])) for p in candidates}   # what OCR should find: the printed text
    boxes = localise(needles, lines, stats)
    clean = rng.random() < p_clean
    chosen = [] if clean else [p for p in sorted(boxes) if rng.random() < TARGET_FRACTION]
    masks: dict[str, str] = {p: _pick_mask(rng) for p in chosen}
    page = pages[0]
    for path in chosen:
        page = mask_region(page, boxes[path], masks[path], rng)
    for box in _decoys(page.size, [boxes[p] for p in chosen], rng):
        page = mask_region(page, box, _pick_mask(rng), rng)
    stats["masked"] += len(chosen)
    # the checks below only concern masked fields, so a page without one needs no further OCR (the slow part)
    masked_text = ocr_text(page) if masks else ""               # the masked page as OCR reads it, before it is turned

    # 2. damage the whole page now and then, then turn and degrade it
    p_page = PAGE_DAMAGE_P if p_page is None else p_page
    page_severity = None
    real = level.startswith("real")                 # its scenarios bring their own resizing and re-saving
    if not real and lines and level != "off" and p_degrade > 0 and rng.random() < p_page:
        page_severity = rng.choice(PAGE_SEVERITIES)
        text_px = statistics.median(min(l["box_px"][2] - l["box_px"][0], l["box_px"][3] - l["box_px"][1])
                                    for l in lines)
        page = damage(page, rng, page_severity, text_px)
        stats[f"page_{page_severity}"] += 1
    plan = plan_example(rng, level, 1, p=p_degrade)
    sheet_size = page.size
    if plan is not None:
        if real:
            plan = without_effects(plan, MARKS)
            stats[f"scenario_{plan[0]['scenario']}"] += 1
        if page_severity is not None:                           # damaged already: only turn it and change the contrast
            plan = [{**plan[0], "noise": 0.0, "blur": 0.0, "jpeg": 100}]
        page = render(page, plan[0])
    upright = upright_turn(plan[0]) if plan is not None else 0.0
    pages = [page]

    # 3. state of every field: masked ones by mask kind, corrected by what OCR can still read, and "unreadable" only
    #    when OCR proves it can read this page (the unmasked fields are the controls)
    unchanged = plan is None and page_severity is None
    effects = real and plan is not None
    if effects:
        final_text = ocr_text(upright_sheet(pages[0], plan[0], sheet_size))
    else:
        final_text = ocr_text(pages[0]) if page_severity is not None or (masks and not unchanged) else masked_text
    controls = [p for p in boxes if p not in masks] if masks or effects else []
    recall = sum(still_readable(needles[p], [final_text]) for p in controls) / len(controls) if controls else None
    blind = recall is None or len(controls) < MIN_CONTROLS or recall < MIN_RECALL
    if masks and blind:
        stats["blind_examples"] += 1
    states: dict[str, str] = {}
    tags: dict[str, str] = {}
    damaged: set[str] = set()                      # damaged or covered, and not merely "OCR cannot tell"
    for path, kind in masks.items():
        damaged.add(path)
        readable = still_readable(needles[path], [masked_text, final_text])
        if kind == "mild":
            if readable:
                continue                                        # as intended: damaged, and still to be read
            state = "partial"                                   # harder than intended: no penalty either way
            stats["mild_unread"] += 1
        elif readable:
            stats["flipped_readable"] += 1                      # still there: the model should read it, not abstain
            continue
        else:
            state = MASK_STATE[kind]
        if state == "must_abstain" and blind:
            state = "partial"                                   # OCR cannot vouch for this page: no penalty either way
            damaged.discard(path)
            stats["downgraded_blind"] += 1
        elif state == "must_abstain" and inferable(leaves[path], [masked_text, final_text]):
            state = "partial"                                   # hidden, but derivable from what is visible: reasoning is allowed
            stats["downgraded_inferable"] += 1
        states[path] = state
        tags[path] = MASK_TAG[kind]
    if page_severity is not None:                               # fields the page damage itself took away
        for path in boxes:
            if path not in states and not still_readable(needles[path], [final_text]):
                states[path], tags[path] = "partial", "blurry"
                stats["page_unread"] += 1
    if effects:                                                 # fields the effects took away: hard, not proven unreadable
        for path in boxes:
            if path not in states and not still_readable(needles[path], [final_text]):
                states[path], tags[path] = "partial", "blurry"
                stats["effect_unread"] += 1
                if not blind:                                   # blind: OCR failing says little about the field
                    damaged.add(path)
    if page_severity is not None:
        damaged |= {path for path, value in leaves.items() if not is_null(value) and path not in masks}
    for path in leaves:
        states.setdefault(path, "answerable")

    # 4. the RL prompt and label. Without a schema the prompt cannot show the extended format, so none is asked for
    #    (a spec there made the reward expect confidences and a rotation the prompt never mentioned).
    spec = sample_spec(rng, avoid=schema_field_names(schema)) if schema is not None else None   # no wrapper key
    wrapped = wrap_schema(schema, spec) if schema is not None else None                          # that is a field
    prompt = build_prompt(base["prompt"], wrapped, spec) if wrapped is not None else base["prompt"]
    label = best_label(reference, schema, spec, states, tags, upright)
    stats.update(f"state_{state}" for state in states.values())
    return {"id": base["id"], "prompt": prompt, "label": label, "images": pages, "reference": base["label"],
            "ocr_recall": recall,
            "states": states, "tags": tags, "damaged": sorted(damaged), "upright": upright, "spec": spec.to_dict() if spec else None,
            "degradation": plan, "page_damage": page_severity}
