"""Synthetic degradation of page images: rotation, skew, noise, blur, JPEG and contrast.

Used by both pipelines with different levels (`soft` for SFT, where the label must stay true; `strong` for RL, where
the model is also asked to report the rotation and to abstain on unreadable fields). Everything is drawn from a
`random.Random` the caller seeds, so the same example always gets the same degradation.

Conventions (used by the RL reward too, so define them once here):
  * `info["angle"]` is the clockwise turn applied to the page to degrade it (a degree in [0, 360)).
  * `upright_turn(info)` is the clockwise turn that puts the degraded page back upright: `(360 - angle) % 360`.
    That is the value an RL answer reports as its rotation.
  * Only rotation (`expand=True`) and the desk border of a phone or screen photo change the image size, and both are
    in the plan, so `degraded_size` is exact without pixels.
  * Level `real` draws one scenario per page (phone photo, scan, fax, chat app, screen photo) with the effects of
    train/augment/effects.py; `real:<scenario>` forces that scenario and `real:turned` is a quarter turn and nothing else.
  * `plan_example` draws every parameter from a seed without touching pixels; `render` applies them.
"""
from __future__ import annotations

import io
import math
import random
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image, ImageFilter

from . import effects as fx

WHITE = (255, 255, 255)


@dataclass(frozen=True)
class Level:
    """Ranges one degradation level draws from. `quarter_p` / `arbitrary_p` are the chances of a 90/180/270 turn or
    of a free angle; a page can get neither (it stays upright apart from skew)."""
    quarter_p: float = 0.0
    arbitrary_p: float = 0.0
    skew_max: float = 0.0          # |angle| in degrees for a small skew (drawn when neither turn is picked)
    arbitrary_max: float = 45.0    # |angle| for a free turn (before it is folded to [0, 360))
    noise_max: float = 0.0         # Gaussian noise sigma, in 0-255 units
    blur_max: float = 0.0          # Gaussian blur radius in pixels
    jpeg_min: int = 100            # lowest JPEG quality drawn (100 = no compression)
    contrast_min: float = 1.0      # lowest contrast factor drawn (1 = unchanged)
    scenarios: tuple[tuple[str, float], ...] = ()   # (name, share): the `real` levels


REAL_SHARES = (("phone", 0.35), ("scan", 0.30), ("fax", 0.10), ("messaging", 0.15), ("screen", 0.10))
REAL_QUARTER_P = 0.30
SKEW = {"phone": 15.0, "scan": 3.0, "fax": 2.0, "messaging": 2.0, "screen": 5.0, "turned": 0.0}
# Added things that a label would have to mention: words (watermark, stamp) and what can pass for a signature.
MARKS = ("watermark", "stamp", "pen_stroke")
COLOUR_LOSS = ("threshold", "dither")


LEVELS: dict[str, Level] = {
    "off": Level(),
    "soft": Level(skew_max=4.0, noise_max=6.0, blur_max=0.6, jpeg_min=60, contrast_min=0.8),
    "strong": Level(quarter_p=0.25, arbitrary_p=0.35, skew_max=8.0, arbitrary_max=45.0, noise_max=25.0,
                    blur_max=2.0, jpeg_min=20, contrast_min=0.4),
    "real": Level(quarter_p=REAL_QUARTER_P, scenarios=REAL_SHARES),
    **{f"real:{name}": Level(quarter_p=REAL_QUARTER_P, scenarios=((name, 1.0),)) for name, _ in REAL_SHARES},
    "real:turned": Level(quarter_p=1.0, scenarios=(("turned", 1.0),)),
}


def level_for(name: str) -> Level:
    if name not in LEVELS:
        raise ValueError(f"unknown degradation level {name!r}; expected one of {sorted(LEVELS)}")
    return LEVELS[name]


def draw(rng: random.Random, level: Level) -> dict[str, Any]:
    """The degradation parameters for one page, all drawn from `rng` (the pixel seed last), so a plan made without
    pixels matches what `render` does with them."""
    if level.scenarios:
        return _draw_real(rng, level)
    roll = rng.random()
    if roll < level.quarter_p:
        angle = float(rng.choice((90, 180, 270)))
    elif roll < level.quarter_p + level.arbitrary_p:
        angle = rng.uniform(-level.arbitrary_max, level.arbitrary_max) % 360
    else:
        angle = rng.uniform(-level.skew_max, level.skew_max) % 360 if level.skew_max else 0.0
    noise = rng.uniform(0, level.noise_max)
    blur = rng.uniform(0, level.blur_max)
    jpeg_roll = rng.random()
    jpeg = rng.randint(min(level.jpeg_min, 95), 95)
    contrast = rng.uniform(level.contrast_min, 1.0)
    return {
        "angle": round(angle % 360, 3),
        "noise": round(noise, 2) if level.noise_max else 0.0,
        "blur": round(blur, 3) if level.blur_max else 0.0,
        "jpeg": jpeg if level.jpeg_min < 95 and jpeg_roll < 0.5 else 100,
        "contrast": round(contrast, 3) if level.contrast_min < 1.0 else 1.0,
        "seed": rng.getrandbits(32),
    }


# ---- the `real` level: one scenario per page ---------------------------------------------------------------

Step = list          # [stage, effect name, parameters]


def _maybe(rng: random.Random, p: float, steps: list[Step], stage: str, name: str, **params: Any) -> None:
    if rng.random() < p:
        steps.append([stage, name, params])


def _marks(rng: random.Random, steps: list[Step]) -> None:
    _maybe(rng, 0.10, steps, "page", "watermark", text=rng.choice(("CONFIDENTIAL", "COPY", "DRAFT", "SAMPLE")),
           alpha=rng.uniform(0.12, 0.25), direction=rng.uniform(25, 55))
    _maybe(rng, 0.15, steps, "page", "stamp", text=rng.choice(("RECEIVED", "SCANNED", "FILED", "ARCHIVE")),
           colour=rng.choice(((190, 40, 40), (40, 60, 170))), alpha=rng.uniform(0.3, 0.5),
           direction=rng.uniform(-20, 20), cx=rng.uniform(0.25, 0.75), cy=rng.uniform(0.2, 0.8))
    _maybe(rng, 0.10, steps, "page", "pen_stroke", colour=rng.choice(((20, 40, 150), (30, 30, 30), (170, 30, 30))))


def _corners(rng: random.Random, strength: float) -> list[list[float]]:
    return [[rng.uniform(0, strength), rng.uniform(0, strength)] for _ in range(4)]


def _glare(rng: random.Random) -> dict[str, float]:
    return {"cx": rng.uniform(0.15, 0.85), "cy": rng.uniform(0.15, 0.85), "radius": rng.uniform(0.1, 0.3),
            "strength": rng.uniform(0.2, 0.45)}


def _cast(rng: random.Random) -> dict[str, Any]:
    warm = rng.uniform(-0.12, 0.12)
    return {"gains": [1 + warm, 1 + rng.uniform(-0.04, 0.04), 1 - warm]}


def _phone(rng: random.Random, steps: list[Step]) -> dict[str, Any]:
    _marks(rng, steps)
    _maybe(rng, 0.15, steps, "page", "cut_edge", side=rng.randrange(4), share=rng.uniform(0.02, 0.07),
           ground=rng.uniform(20, 120))
    shape = rng.random()
    if shape < 0.15:
        creases = [[rng.uniform(0.25, 0.75), rng.random() < 0.4] for _ in range(rng.choice((1, 2)))]
        steps.append(["paper", "fold", {"creases": creases, "shade": rng.uniform(0.08, 0.2), "kink": rng.uniform(-8, 8)}])
    elif shape < 0.25:
        steps.append(["paper", "crumple", {"amp": rng.uniform(2, 7), "cells": rng.randint(8, 16),
                                           "shade": rng.uniform(0.08, 0.18)}])
    elif shape < 0.33:
        steps.append(["paper", "curl", {"amp": rng.uniform(-0.025, 0.025), "shade": rng.uniform(0.05, 0.2)}])
    elif shape < 0.39:
        steps.append(["paper", "corner_lift", {"corner": [rng.choice((0.0, 1.0)), rng.choice((0.0, 1.0))],
                                               "amp": rng.uniform(15, 40), "shade": rng.uniform(0.1, 0.3)}])
    elif shape < 0.44:
        steps.append(["paper", "book", {"left": rng.random() < 0.5, "amp": rng.uniform(0.015, 0.04),
                                        "shade": rng.uniform(0.15, 0.4)}])
    _maybe(rng, 0.20, steps, "scene", "finger", left=rng.random() < 0.5, heights=[rng.uniform(0.2, 0.9) for _ in range(4)],
           skin=rng.choice(((224, 172, 140), (190, 135, 100), (140, 95, 70), (240, 200, 175))))
    _maybe(rng, 0.35, steps, "light", "shadow", polygon=[[rng.uniform(-0.2, 1.2), rng.uniform(-0.2, 1.2)] for _ in range(4)],
           factor=rng.uniform(0.6, 0.82))
    _maybe(rng, 0.30, steps, "light", "uneven_light", direction=rng.uniform(0, 2 * math.pi), strength=rng.uniform(0.15, 0.4))
    _maybe(rng, 0.15, steps, "light", "low_light", gain=rng.uniform(0.62, 0.82), noise=rng.uniform(2, 6))
    _maybe(rng, 0.15, steps, "light", "glare", **_glare(rng))
    _maybe(rng, 0.30, steps, "light", "color_cast", **_cast(rng))
    blur = rng.random()
    if blur < 0.25:
        steps.append(["lens", "defocus", {"sigma": rng.uniform(0.4, 1.0)}])
    elif blur < 0.40:
        steps.append(["lens", "motion_blur", {"length": rng.uniform(2, 4.5), "direction": rng.uniform(0, 180)}])
    _maybe(rng, 0.5, steps, "lens", "sensor_noise", sigma=rng.uniform(1, 7))
    steps.append(["save", "jpeg", {"quality": rng.randint(55, 92)}])
    clutter = [[rng.choice((rng.uniform(-0.02, 0.05), rng.uniform(0.95, 1.02))), rng.random(), rng.uniform(0.03, 0.12),
                rng.uniform(0.02, 0.2), [rng.randint(20, 235) for _ in range(3)]]
               for _ in range(rng.choice((0, 0, 1, 2, 3)))]
    return {"margin": [rng.uniform(0.02, 0.12), rng.uniform(0.02, 0.12)], "corners": _corners(rng, 0.07),
            "desk": {"colour": rng.choice(((45, 40, 38), (120, 85, 55), (160, 160, 158), (30, 55, 80), (205, 195, 180))),
                     "grain": rng.randint(20, 120), "clutter": clutter}}


def _scan(rng: random.Random, steps: list[Step]) -> None:
    _marks(rng, steps)
    _maybe(rng, 0.20, steps, "page", "ink", spread=rng.random() < 0.5, mix=rng.uniform(0.4, 0.9))
    _maybe(rng, 0.20, steps, "page", "bleed_through", alpha=rng.uniform(0.06, 0.15), dx=rng.uniform(-0.03, 0.03),
           dy=rng.uniform(-0.03, 0.03))
    _maybe(rng, 0.25, steps, "page", "texture", strength=rng.uniform(0.02, 0.08), fibres=rng.randint(200, 900))
    _maybe(rng, 0.10, steps, "page", "staple", left=rng.random() < 0.7)
    _maybe(rng, 0.10, steps, "page", "cut_edge", side=rng.randrange(4), share=rng.uniform(0.02, 0.06),
           ground=rng.choice((0.0, 60.0)))
    _maybe(rng, 0.25, steps, "scene", "roller_streaks",
           streaks=[[rng.random(), rng.uniform(2, 14), rng.uniform(-45, 25)] for _ in range(rng.randint(1, 4))])
    _maybe(rng, 0.40, steps, "scene", "speckle", density=rng.uniform(5e-5, 5e-4))
    _maybe(rng, 0.30, steps, "lens", "defocus", sigma=rng.uniform(0.3, 0.9))
    steps.append(["save", "jpeg", {"quality": rng.randint(55, 95)}])


def _fax(rng: random.Random, steps: list[Step]) -> None:
    kind = rng.choice(("threshold", "dither", "copy", "faded"))
    if kind == "faded":
        steps.append(["scene", "faded", {"strength": rng.uniform(0.45, 0.75)}])
    elif kind == "copy":
        steps.append(["scene", "photocopy", {"rounds": rng.randint(1, 3), "contrast": rng.uniform(1.1, 1.35),
                                             "noise": rng.uniform(3, 9)}])
    else:
        _maybe(rng, 0.5, steps, "scene", "fax_lines", factor=rng.uniform(1.1, 1.7), dropped=rng.uniform(0, 0.003))
        steps.append(["scene", kind, {"bias": rng.randint(8, 18)}])
    _maybe(rng, 0.4, steps, "scene", "speckle", density=rng.uniform(5e-5, 4e-4))


def _messaging(rng: random.Random, steps: list[Step]) -> None:
    qualities = [rng.randint(45, 80) for _ in range(rng.choice((1, 1, 2, 3)))]
    steps.append(["save", "messaging", {"long_side": rng.choice((1600, 1600, 1280, 1024)), "qualities": qualities}])


def _screen(rng: random.Random, steps: list[Step]) -> dict[str, Any]:
    _maybe(rng, 0.5, steps, "scene", "pixel_grid", step=rng.uniform(3, 6), strength=rng.uniform(0.04, 0.12))
    steps.append(["scene", "moire", {"period": rng.uniform(6, 22), "direction": rng.uniform(0, math.pi),
                                     "cross": rng.uniform(0.05, 0.35), "strength": rng.uniform(0.04, 0.14)}])
    _maybe(rng, 0.35, steps, "light", "glare", **_glare(rng))
    _maybe(rng, 0.5, steps, "light", "color_cast", **_cast(rng))
    _maybe(rng, 0.3, steps, "lens", "defocus", sigma=rng.uniform(0.3, 1.0))
    steps.append(["save", "jpeg", {"quality": rng.randint(60, 92)}])
    return {"margin": [rng.uniform(0.0, 0.07), rng.uniform(0.0, 0.07)], "corners": _corners(rng, 0.04),
            "desk": {"colour": rng.choice(((12, 12, 14), (35, 35, 40), (70, 70, 74))), "grain": 40, "clutter": []}}


SCENARIOS = {"phone": _phone, "scan": _scan, "fax": _fax, "messaging": _messaging, "screen": _screen,
             "turned": lambda rng, steps: None}


def _draw_real(rng: random.Random, level: Level) -> dict[str, Any]:
    names, shares = zip(*level.scenarios)
    scenario = rng.choices(names, weights=shares)[0]
    quarter = float(rng.choice((90, 180, 270))) if rng.random() < level.quarter_p else 0.0
    skew = rng.uniform(-SKEW[scenario], SKEW[scenario])
    if rng.random() < 0.5 and scenario != "phone":       # many scans and screenshots are exactly straight
        skew = 0.0
    steps: list[Step] = []
    camera = SCENARIOS[scenario](rng, steps)
    return {"angle": round((quarter + skew) % 360, 3), "scenario": scenario, "effects": steps, "camera": camera,
            "noise": 0.0, "blur": 0.0, "jpeg": 100, "contrast": 1.0, "seed": rng.getrandbits(32)}


def without_effects(plan: list[dict[str, Any]], names: tuple[str, ...]) -> list[dict[str, Any]]:
    """The plan without these effects (for examples whose label they would falsify). None of them changes the size."""
    return [{**info, "effects": [s for s in info["effects"] if s[1] not in names]} if "effects" in info else info
            for info in plan]


def plan_example(rng: random.Random, level: str | Level, n_pages: int, p: float = 1.0) -> list[dict[str, Any]] | None:
    """Parameters for every page of one example, or None when the example is left clean (chance `p`). Consumes
    `rng` in a fixed order, so the plan can be made from the seed alone, without images."""
    lvl = level_for(level) if isinstance(level, str) else level
    if rng.random() >= p:
        return None
    return [draw(rng, lvl) for _ in range(n_pages)]


def upright_turn(info: dict[str, Any]) -> float:
    """Clockwise degrees that bring the degraded page back upright, in [0, 360)."""
    return round((360 - info.get("angle", 0.0)) % 360, 3)


def upright_sheet(out: Image.Image, info: dict, size: tuple[int, int]) -> Image.Image:
    """The degraded page turned back, cut to the sheet: without this OCR reads a page lost in a large canvas of desk
    and turned corners, and scores the canvas rather than the damage. The sheet stays near the centre."""
    upright = upright_turn(info)
    if upright:
        out = out.rotate(-upright, expand=True, resample=Image.Resampling.BICUBIC, fillcolor=(255, 255, 255))
    width, height = min(out.width, round(size[0] * 1.04)), min(out.height, round(size[1] * 1.04))
    left, top = (out.width - width) // 2, (out.height - height) // 2
    return out.crop((left, top, left + width, top + height))


def rotated_size(width: int, height: int, angle: float) -> tuple[int, int]:
    """Size PIL gives `Image.rotate(..., expand=True)` for a turn of `angle` degrees, without rotating. Mirrors
    PIL's arithmetic: matrix entries rounded to 15 decimals, corners taken about the centre, then ceil(max) -
    floor(min). Checked against real rotations in tests/test_degrade.py."""
    angle %= 360
    if angle % 90 == 0:
        return (height, width) if angle % 180 == 90 else (width, height)
    t = math.radians(angle)
    cos, sin = round(math.cos(t), 15), round(math.sin(t), 15)
    cx, cy = width / 2.0, height / 2.0
    xs, ys = [], []
    for x, y in ((0, 0), (width, 0), (width, height), (0, height)):
        dx, dy = x - cx, y - cy
        xs.append(cos * dx + sin * dy + cx)
        ys.append(-sin * dx + cos * dy + cy)
    return math.ceil(max(xs)) - math.floor(min(xs)), math.ceil(max(ys)) - math.floor(min(ys))


def degraded_size(width: int, height: int, info: dict[str, Any]) -> tuple[int, int]:
    """Size of the image `degrade` returns for a page of this size and these parameters."""
    width, height = rotated_size(width, height, info.get("angle", 0.0))
    camera = info.get("camera")
    if camera:
        width += 2 * round(width * camera["margin"][0])
        height += 2 * round(height * camera["margin"][1])
    return width, height


def _turn(image: Image.Image, angle: float) -> Image.Image:
    """Clockwise turn (PIL's rotate is counter-clockwise, hence the minus)."""
    if angle % 360 == 0:
        return image
    return image.rotate(-angle, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=WHITE)


def _render_real(image: Image.Image, info: dict[str, Any]) -> Image.Image:
    """Stages in the order they happen to a real sheet: marks and print damage, paper shape, how it lies (turn),
    the camera and what is around it, light, lens, then saving."""
    gen = np.random.default_rng(info["seed"])

    def apply(page: np.ndarray, stage: str) -> np.ndarray:
        for step_stage, name, params in info["effects"]:
            if step_stage == stage:
                page = fx.EFFECTS[name](page, params, gen).astype(np.float32)
        return page

    page = apply(apply(np.asarray(image.convert("RGB"), dtype=np.float32), "page"), "paper")
    sheet = Image.fromarray(np.clip(page, 0, 255).astype(np.uint8))
    camera, angle = info.get("camera"), info["angle"]
    if camera:
        turned = np.asarray(_turn(sheet, angle), dtype=np.float32)
        mask = Image.new("L", sheet.size, 255)
        if angle % 360:
            mask = mask.rotate(-angle, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=0)
        height, width = turned.shape[:2]
        size = degraded_size(image.width, image.height, info)
        assert (width, height) == rotated_size(image.width, image.height, angle)
        ground = fx.desk(size, camera["desk"], gen)
        page = fx.photograph(turned, np.asarray(mask, dtype=np.float32) / 255, ground, camera["corners"])
    else:
        page = np.asarray(_turn(sheet, angle), dtype=np.float32)
    for stage in ("scene", "light", "lens", "save"):
        page = apply(page, stage)
    return Image.fromarray(np.clip(page, 0, 255).astype(np.uint8))


def render(image: Image.Image, info: dict[str, Any]) -> Image.Image:
    """Applies one page's planned degradation. Deterministic: the same `info` always gives the same pixels."""
    if "effects" in info:
        return _render_real(image, info)
    out = _turn(image.convert("RGB"), info["angle"])
    if info["contrast"] != 1.0:
        out = Image.fromarray(np.clip(
            (np.asarray(out, dtype=np.float32) - 128) * info["contrast"] + 128, 0, 255).astype(np.uint8))
    if info["noise"]:
        gen = np.random.default_rng(info["seed"])
        arr = np.asarray(out, dtype=np.float32) + gen.normal(0, info["noise"], size=(out.height, out.width, 3))
        out = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    if info["blur"]:
        out = out.filter(ImageFilter.GaussianBlur(radius=info["blur"]))
    if info["jpeg"] < 100:
        buffer = io.BytesIO()
        out.save(buffer, format="JPEG", quality=info["jpeg"])
        buffer.seek(0)
        with Image.open(buffer) as reread:
            out = reread.convert("RGB")
    return out


# ---- compression and re-saving damage, in three severities ------------------------------------------------
# The recipe of Real-ESRGAN (arXiv 2107.10833), two rounds of blur -> resize -> noise -> JPEG, with the strength
# tied to how many pixels tall the text is left at its smallest point: print is comfortable above about 11 px and
# breaks down around 5 px.

@dataclass(frozen=True)
class Severity:
    text_px: tuple[float, float]      # text height left at the smallest point
    blur: tuple[float, float]         # Gaussian sigma of the first round, in pixels
    noise: tuple[float, float]        # Gaussian noise sigma, 0-255 units
    jpeg: tuple[int, int]             # JPEG quality


SEVERITIES: dict[str, Severity] = {
    "mild": Severity((11.0, 14.0), (0.2, 0.8), (1.0, 6.0), (60, 90)),
    "medium": Severity((8.0, 10.0), (0.3, 0.9), (3.0, 10.0), (40, 70)),
    "severe": Severity((3.6, 4.8), (0.6, 1.4), (5.0, 15.0), (25, 50)),
}
RESAMPLING = (Image.Resampling.BOX, Image.Resampling.BILINEAR, Image.Resampling.BICUBIC)
SHARPEN_P = 0.2                       # an over-sharpened save now and then: the halos ("ringing") of real re-saves


def _noisy(image: Image.Image, sigma: float, gen: np.random.Generator) -> Image.Image:
    """Gray noise (the same on the three channels), as scans and recompressed documents mostly show."""
    arr = np.asarray(image, dtype=np.float32) + gen.normal(0, sigma, (image.height, image.width, 1))
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def _saved(image: Image.Image, quality: int) -> Image.Image:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    with Image.open(buffer) as reread:
        return reread.convert("RGB")


def damage(image: Image.Image, rng: random.Random, severity: str, text_px: float) -> Image.Image:
    """The image (a crop or a whole page) as if it had been resized, pasted and saved again: same size, deterministic
    for the same `rng`. `text_px` is the height of its text in pixels; text is shrunk to the severity's height and
    never enlarged."""
    if severity not in SEVERITIES:
        raise ValueError(f"unknown severity {severity!r}; expected one of {list(SEVERITIES)}")
    level = SEVERITIES[severity]
    out = image.convert("RGB")
    size = out.size
    smallest = max(1.0, text_px / rng.uniform(*level.text_px))        # the total shrink factor
    first = smallest ** rng.uniform(0.35, 0.65)                       # shared between the two rounds
    gen = np.random.default_rng(rng.getrandbits(32))
    for round_number, factor in enumerate((first, smallest)):
        weaker = 1.0 if round_number == 0 else 0.6
        out = out.filter(ImageFilter.GaussianBlur(radius=rng.uniform(*level.blur) * weaker))
        target = (max(1, round(size[0] / factor)), max(1, round(size[1] / factor)))
        out = out.resize(target, rng.choice(RESAMPLING))
        out = _noisy(out, rng.uniform(*level.noise) * weaker, gen)
        out = _saved(out, rng.randint(*level.jpeg))
    out = out.resize(size, rng.choice(RESAMPLING[1:]))
    if rng.random() < SHARPEN_P:
        out = out.filter(ImageFilter.UnsharpMask(radius=1.5, percent=80, threshold=2))
    return _saved(out, rng.randint(max(level.jpeg[0], 50), 95))


def degrade(image: Image.Image, rng: random.Random, level: str | Level = "soft") -> tuple[Image.Image, dict[str, Any]]:
    """One page: draw its parameters and render them. Returns the image and `info` (with `upright`)."""
    info = draw(rng, level_for(level) if isinstance(level, str) else level)
    return render(image, info), {**info, "upright": upright_turn(info)}
