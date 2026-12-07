"""The effects of the `real` degradation level (train/augment/degrade.py): paper shape, camera, light, scanner, fax,
screen and marks.

Every effect is `fn(page, params, gen) -> page` on a float32 HxWx3 array in 0-255, keeps the size, and takes all its
randomness from `params` (drawn with the plan) and `gen` (a numpy Generator seeded from the plan).

The label must stay true, so:
  * warps shrink the page inside its frame first, so nothing is pushed out;
  * opaque things (finger, pen, staple, a cut edge) only go where there is no ink;
  * things that go over text (glare, shadow, stamp, watermark) leave it readable.

Sizes in pixels are given for a page whose long side is 1600 px and scaled to the page (`_scale`), so a small receipt
is not destroyed by the same numbers as a full scan.
"""
from __future__ import annotations

import io
import math
from typing import Any, Callable

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

Params = dict[str, Any]
REFERENCE_SIDE = 1600.0
MARGIN_BAND = 0.07          # pen strokes stay this close to the border, away from fields and checkboxes


def _scale(page: np.ndarray) -> float:
    return max(page.shape[:2]) / REFERENCE_SIDE


def _clip(page: np.ndarray) -> np.ndarray:
    return np.clip(page, 0, 255).astype(np.float32)


def _gray(page: np.ndarray) -> np.ndarray:
    return page @ np.array([0.299, 0.587, 0.114], dtype=np.float32)


def ink_mask(page: np.ndarray, grow: float = 6.0) -> np.ndarray:
    """True where there is content (clearly darker than the paper), grown by `grow` reference pixels. A page on a dark
    ground counts as content nearly everywhere, so opaque effects then stay away."""
    gray = _gray(page)
    paper = float(np.percentile(gray, 90))
    ink = (gray < paper - 50).astype(np.uint8)
    k = max(3, round(grow * _scale(page)) * 2 + 1)
    return cv2.dilate(ink, np.ones((k, k), np.uint8)).astype(bool)


def _field(shape: tuple[int, int], cells: int, gen: np.random.Generator) -> np.ndarray:
    """Smooth random field in [-1, 1]: a coarse grid of `cells` along the long side, upsampled."""
    h, w = shape
    long = max(h, w)
    grid = gen.uniform(-1, 1, (max(2, round(cells * h / long)), max(2, round(cells * w / long)))).astype(np.float32)
    return cv2.resize(grid, (w, h), interpolation=cv2.INTER_CUBIC)


def _blob(shape: tuple[int, int], cx: float, cy: float, radius: float) -> np.ndarray:
    """Round spot with value 1 at (cx, cy), both as fractions of the page, fading out over `radius` of the long side."""
    h, w = shape
    sh, sw = max(2, h // 8), max(2, w // 8)                  # smooth, so computed small and enlarged
    y, x = np.mgrid[0:sh, 0:sw].astype(np.float32)
    r = radius * max(h, w)
    spot = np.exp(-(((x * w / sw - cx * w) / r) ** 2 + ((y * h / sh - cy * h) / r) ** 2))
    return cv2.resize(spot, (w, h), interpolation=cv2.INTER_LINEAR)


def _noise(shape: tuple[int, int], sigma: float, gen: np.random.Generator) -> np.ndarray:
    """Gray noise, HxWx1."""
    return gen.standard_normal((*shape, 1), dtype=np.float32) * np.float32(sigma)


# ---- paper shape ------------------------------------------------------------------------------------------

def _warp(page: np.ndarray, dx: np.ndarray, dy: np.ndarray, paper: float = 245.0) -> np.ndarray:
    """Moves pixels by (dx, dy), after shrinking the page far enough that no content leaves the frame."""
    h, w = page.shape[:2]
    mx = int(math.ceil(float(np.abs(dx).max()))) + 1
    my = int(math.ceil(float(np.abs(dy).max()))) + 1
    inner = cv2.resize(page, (max(1, w - 2 * mx), max(1, h - 2 * my)), interpolation=cv2.INTER_AREA)
    inset = cv2.copyMakeBorder(inner, my, h - my - inner.shape[0], mx, w - mx - inner.shape[1], cv2.BORDER_REPLICATE)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    return cv2.remap(inset, x + dx.astype(np.float32), y + dy.astype(np.float32), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=(paper, paper, paper))


def fold(page: np.ndarray, p: Params, gen: np.random.Generator) -> np.ndarray:
    """One or two straight creases: a lit and a shaded side, and a slight kink in the lines."""
    h, w = page.shape[:2]
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    shade = np.ones((h, w), np.float32)
    dy = np.zeros((h, w), np.float32)
    width = max(2.0, 18 * _scale(page))
    for pos, vertical in p["creases"]:
        d = (x - pos * w) if vertical else (y - pos * h)
        ridge = np.exp(-np.abs(d) / width)
        shade *= 1 + np.sign(d) * p["shade"] * ridge - 0.5 * p["shade"] * np.exp(-np.abs(d) / (width * 0.15))
        dy += p["kink"] * _scale(page) * np.exp(-np.abs(d) / (width * 4))
    return _warp(_clip(page * shade[..., None]), np.zeros_like(dy), dy)


def crumple(page: np.ndarray, p: Params, gen: np.random.Generator) -> np.ndarray:
    h, w = page.shape[:2]
    amp = p["amp"] * _scale(page)
    height = _field((h, w), p["cells"], gen)
    gy, gx = np.gradient(cv2.GaussianBlur(height, (0, 0), max(1.0, 6 * _scale(page))))
    slope = gx + gy
    slope /= max(float(np.abs(slope).max()), 1e-6)
    out = _warp(page, amp * _field((h, w), p["cells"], gen), amp * _field((h, w), p["cells"], gen))
    return _clip(out * (1 + p["shade"] * slope)[..., None])


def curl(page: np.ndarray, p: Params, gen: np.random.Generator) -> np.ndarray:
    """Paper rolled like a receipt or a letter out of an envelope: lines bend in an arc, shading follows."""
    h, w = page.shape[:2]
    x = np.linspace(0, 1, w, dtype=np.float32)[None, :].repeat(h, 0)
    dy = p["amp"] * h * np.sin(np.pi * x)
    out = _warp(page, np.zeros_like(dy), dy)
    return _clip(out * (1 - p["shade"] * np.cos(np.pi * x) ** 2)[..., None])


def corner_lift(page: np.ndarray, p: Params, gen: np.random.Generator) -> np.ndarray:
    h, w = page.shape[:2]
    cx, cy = p["corner"]
    near = _blob((h, w), cx, cy, 0.3)
    amp = p["amp"] * _scale(page)
    out = _warp(page, amp * near * (1 if cx < 0.5 else -1), amp * near * (1 if cy < 0.5 else -1))
    return _clip(out * (1 - p["shade"] * near)[..., None])


def book(page: np.ndarray, p: Params, gen: np.random.Generator) -> np.ndarray:
    """The curve and shadow next to a book's binding, on the left or the right."""
    h, w = page.shape[:2]
    x = np.linspace(0, 1, w, dtype=np.float32)
    near = np.exp(-((x if p["left"] else 1 - x) / 0.12))[None, :].repeat(h, 0)
    y = np.linspace(-1, 1, h, dtype=np.float32)[:, None]
    out = _warp(page, np.zeros_like(near), p["amp"] * h * near * y)
    return _clip(out * (1 - p["shade"] * near)[..., None])


# ---- light ------------------------------------------------------------------------------------------------

def shadow(page: np.ndarray, p: Params, gen: np.random.Generator) -> np.ndarray:
    """A soft-edged shadow of a hand, phone or head over part of the page."""
    h, w = page.shape[:2]
    sh, sw = max(2, h // 8), max(2, w // 8)
    mask = np.zeros((sh, sw), np.float32)
    corners = np.array([[x * sw, y * sh] for x, y in p["polygon"]], np.int32)
    cv2.fillConvexPoly(mask, cv2.convexHull(corners), 1.0)
    mask = cv2.GaussianBlur(mask, (0, 0), max(0.5, 5 * _scale(page)))
    mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)
    return _clip(page * (1 - (1 - p["factor"]) * mask)[..., None])


def low_light(page: np.ndarray, p: Params, gen: np.random.Generator) -> np.ndarray:
    return _clip(page * p["gain"] + _noise(page.shape[:2], p["noise"], gen))


def uneven_light(page: np.ndarray, p: Params, gen: np.random.Generator) -> np.ndarray:
    h, w = page.shape[:2]
    x = np.linspace(-0.5, 0.5, w, dtype=np.float32)[None, :]
    y = np.linspace(-0.5, 0.5, h, dtype=np.float32)[:, None]
    t = x * np.float32(np.cos(p["direction"])) + y * np.float32(np.sin(p["direction"]))
    return _clip(page * (1 + p["strength"] * t)[..., None])


def glare(page: np.ndarray, p: Params, gen: np.random.Generator) -> np.ndarray:
    """Flash or lamp reflection: pushes towards white, never all the way, so text under it stays visible."""
    g = (p["strength"] * _blob(page.shape[:2], p["cx"], p["cy"], p["radius"]))[..., None]
    return _clip(page + g * (255 - page))


def color_cast(page: np.ndarray, p: Params, gen: np.random.Generator) -> np.ndarray:
    return _clip(page * np.array(p["gains"], np.float32))


def defocus(page: np.ndarray, p: Params, gen: np.random.Generator) -> np.ndarray:
    return cv2.GaussianBlur(page, (0, 0), max(0.2, p["sigma"] * _scale(page)))


def motion_blur(page: np.ndarray, p: Params, gen: np.random.Generator) -> np.ndarray:
    k = max(3, round(p["length"] * _scale(page)) | 1)
    kernel = np.zeros((k, k), np.float32)
    kernel[k // 2, :] = 1.0
    turn = cv2.getRotationMatrix2D((k // 2, k // 2), p["direction"], 1.0)
    kernel = cv2.warpAffine(kernel, turn, (k, k))
    return cv2.filter2D(page, -1, kernel / max(float(kernel.sum()), 1e-6))


def sensor_noise(page: np.ndarray, p: Params, gen: np.random.Generator) -> np.ndarray:
    return _clip(page + _noise(page.shape[:2], p["sigma"], gen))


# ---- scanner, copier, fax ---------------------------------------------------------------------------------

def speckle(page: np.ndarray, p: Params, gen: np.random.Generator) -> np.ndarray:
    """Dust: tiny dark and light dots."""
    h, w = page.shape[:2]
    out = page.copy()
    dot = max(1, round(2 * _scale(page)))
    for colour in (30.0, 235.0):
        seeds = (gen.random((h, w)) < p["density"]).astype(np.uint8)
        out[cv2.dilate(seeds, np.ones((dot, dot), np.uint8)).astype(bool)] = colour
    return out


def texture(page: np.ndarray, p: Params, gen: np.random.Generator) -> np.ndarray:
    """Recycled or rough paper: blotches and short fibres."""
    h, w = page.shape[:2]
    out = page * (1 + p["strength"] * _field((h, w), 60, gen))[..., None]
    fibres = np.zeros((h, w), np.float32)
    length = 14 * _scale(page)
    for x, y, a in zip(gen.uniform(0, w, p["fibres"]), gen.uniform(0, h, p["fibres"]),
                       gen.uniform(0, math.pi, p["fibres"])):
        cv2.line(fibres, (int(x), int(y)), (int(x + length * math.cos(a)), int(y + length * math.sin(a))), 1.0, 1)
    return _clip(out - 40 * fibres[..., None])


def bleed_through(page: np.ndarray, p: Params, gen: np.random.Generator) -> np.ndarray:
    """The back of a thin sheet showing through: the page mirrored, faint, blurred and shifted."""
    back = cv2.GaussianBlur(page[:, ::-1], (0, 0), max(0.5, 1.5 * _scale(page)))
    back = np.roll(back, (round(p["dy"] * page.shape[0]), round(p["dx"] * page.shape[1])), axis=(0, 1))
    return _clip(page - p["alpha"] * (255 - back))


def roller_streaks(page: np.ndarray, p: Params, gen: np.random.Generator) -> np.ndarray:
    w = page.shape[1]
    x = np.arange(w, dtype=np.float32)
    band = np.zeros(w, np.float32)
    for pos, width, level in p["streaks"]:
        band += level * np.exp(-(((x - pos * w) / max(1.0, width * _scale(page))) ** 2))
    grain = 0.7 + 0.3 * _field(page.shape[:2], 200, gen)
    return _clip(page + (band[None, :] * grain)[..., None])


def ink(page: np.ndarray, p: Params, gen: np.random.Generator) -> np.ndarray:
    """Ink that spread (thicker strokes) or did not take (thinner, broken ones), mixed with the original."""
    if _scale(page) < 0.5:                                 # strokes one pixel wide would vanish
        return page
    op = cv2.erode if p["spread"] else cv2.dilate         # on dark-on-light pages erode grows the ink
    k = 2 if _scale(page) < 1.5 else 3
    changed = op(page, np.ones((k, k), np.uint8))
    return _clip(page * (1 - p["mix"]) + changed * p["mix"])


def threshold(page: np.ndarray, p: Params, gen: np.random.Generator) -> np.ndarray:
    """Black-and-white scan or fax. Local threshold, so shaded areas do not turn solid black."""
    block = max(15, round(51 * _scale(page)) | 1)
    gray = np.clip(_gray(page), 0, 255).astype(np.uint8)
    bw = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block, p["bias"])
    return np.repeat(bw[..., None].astype(np.float32), 3, axis=2)


def dither(page: np.ndarray, p: Params, gen: np.random.Generator) -> np.ndarray:
    gray = Image.fromarray(np.clip(_gray(page), 0, 255).astype(np.uint8))
    return np.asarray(gray.convert("1").convert("RGB"), dtype=np.float32)


def fax_lines(page: np.ndarray, p: Params, gen: np.random.Generator) -> np.ndarray:
    """Fax resolution (coarser down the page than across) and a few dropped scan lines."""
    h, w = page.shape[:2]
    small = cv2.resize(page, (w, max(1, round(h / p["factor"]))), interpolation=cv2.INTER_AREA)
    out = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    out[gen.random(h) < p["dropped"]] = 255.0
    return out


def faded(page: np.ndarray, p: Params, gen: np.random.Generator) -> np.ndarray:
    """Old thermal receipt or low toner: pale print, uneven from top to bottom."""
    h = page.shape[0]
    rows = cv2.resize(gen.uniform(-1, 1, (12, 1)).astype(np.float32), (1, h), interpolation=cv2.INTER_CUBIC)
    strength = np.clip(p["strength"] * (1 + 0.25 * rows), 0.35, 1.0)[..., None]
    return _clip(255 - (255 - page) * strength)


def photocopy(page: np.ndarray, p: Params, gen: np.random.Generator) -> np.ndarray:
    """Printed and scanned again, `rounds` times: harder contrast, soft edges, grain."""
    out = page
    for _ in range(p["rounds"]):
        out = cv2.GaussianBlur(out, (0, 0), max(0.3, 0.7 * _scale(page)))
        out = _clip((out - 128) * p["contrast"] + 128 + _noise(page.shape[:2], p["noise"], gen))
    return out


# ---- sending and screens ----------------------------------------------------------------------------------

def _jpeg(page: np.ndarray, quality: int) -> np.ndarray:
    buffer = io.BytesIO()
    Image.fromarray(np.clip(page, 0, 255).astype(np.uint8)).save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    with Image.open(buffer) as reread:
        return np.asarray(reread.convert("RGB"), dtype=np.float32)


def jpeg(page: np.ndarray, p: Params, gen: np.random.Generator) -> np.ndarray:
    return _jpeg(page, p["quality"])


def messaging(page: np.ndarray, p: Params, gen: np.random.Generator) -> np.ndarray:
    """What a chat app does: shrink the long side, save as JPEG, sometimes forwarded and saved again. Returned at the
    original size. A page is never shrunk below 900 px (or its own size if smaller)."""
    h, w = page.shape[:2]
    long = max(h, w)
    target = max(min(long, 900), min(long, p["long_side"]))
    size = (max(1, round(w * target / long)), max(1, round(h * target / long)))
    small = cv2.resize(page, size, interpolation=cv2.INTER_AREA)
    for quality in p["qualities"]:
        small = _jpeg(small, quality)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


def moire(page: np.ndarray, p: Params, gen: np.random.Generator) -> np.ndarray:
    """The wavy colour bands of a screen photographed by a camera."""
    h, w = page.shape[:2]
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    period = max(3.0, p["period"] * _scale(page))
    sines, cosines = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
    for angle, stretch in ((p["direction"], 1.0), (p["direction"] + p["cross"], 1.07)):
        step = np.float32(2 * math.pi / (period * stretch))
        phase = x * (step * np.float32(math.cos(angle))) + y * (step * np.float32(math.sin(angle)))
        sines += np.sin(phase)
        cosines += np.cos(phase)
    out = page.copy()
    for channel in range(3):                              # sin(phase + shift), without three more sines
        shift = channel * 2.1
        out[..., channel] *= 1 + p["strength"] / 2 * (sines * math.cos(shift) + cosines * math.sin(shift))
    return _clip(out)


def pixel_grid(page: np.ndarray, p: Params, gen: np.random.Generator) -> np.ndarray:
    step = max(3, round(p["step"] * _scale(page)))
    out = page.copy()
    out[::step] *= 1 - p["strength"]
    out[:, ::step] *= 1 - p["strength"]
    return out


# ---- marks and objects ------------------------------------------------------------------------------------

def _overlay(page: np.ndarray, text: str, size: float, box: bool, colour: tuple[int, int, int], alpha: float,
             direction: float, cx: float, cy: float) -> np.ndarray:
    h, w = page.shape[:2]
    font = ImageFont.load_default(size=max(10, round(size)))
    left, top, right, bottom = font.getbbox(text)
    pad = max(4, round(size * 0.35))
    stamp = Image.new("L", (right - left + 2 * pad, bottom - top + 2 * pad), 0)
    draw = ImageDraw.Draw(stamp)
    draw.text((pad - left, pad - top), text, font=font, fill=255)
    if box:
        draw.rectangle((1, 1, stamp.width - 2, stamp.height - 2), outline=255, width=max(1, round(size * 0.08)))
    stamp = stamp.rotate(direction, expand=True, resample=Image.Resampling.BILINEAR)
    layer = Image.new("L", (w, h), 0)
    layer.paste(stamp, (round(cx * w - stamp.width / 2), round(cy * h - stamp.height / 2)))
    a = (alpha * np.asarray(layer, dtype=np.float32) / 255)[..., None]
    return page * (1 - a) + a * np.array(colour, np.float32)


def watermark(page: np.ndarray, p: Params, gen: np.random.Generator) -> np.ndarray:
    size = 0.7 * page.shape[1] / max(4, len(p["text"])) * 1.4
    return _overlay(page, p["text"], size, False, (110, 110, 110), p["alpha"], p["direction"], 0.5, 0.5)


def stamp(page: np.ndarray, p: Params, gen: np.random.Generator) -> np.ndarray:
    return _overlay(page, p["text"], 46 * _scale(page), True, tuple(p["colour"]), p["alpha"], p["direction"],
                    p["cx"], p["cy"])


def pen_stroke(page: np.ndarray, p: Params, gen: np.random.Generator) -> np.ndarray:
    """A scribble in the outer margin, only where there is nothing underneath."""
    h, w = page.shape[:2]
    busy = ink_mask(page)
    thickness = max(1, round(3 * _scale(page)))
    for _ in range(12):
        length = gen.uniform(0.08, 0.2) * w
        top = gen.random() < 0.5
        x0 = gen.uniform(0, max(1.0, w - length))
        y0 = gen.uniform(0, MARGIN_BAND * h * 0.6) + (0 if top else h * (1 - MARGIN_BAND * 0.8))
        xs = np.linspace(x0, x0 + length, 24)
        ys = y0 + np.sin(np.linspace(0, gen.uniform(4, 14), 24)) * MARGIN_BAND * h * 0.15
        layer = np.zeros((h, w), np.uint8)
        cv2.polylines(layer, [np.stack([xs, ys], 1).astype(np.int32)], False, 1, thickness)
        where = layer.astype(bool)
        if where.any() and not (where & busy).any():
            out = page.copy()
            out[where] = np.array(p["colour"], np.float32)
            return out
    return page


def staple(page: np.ndarray, p: Params, gen: np.random.Generator) -> np.ndarray:
    """A staple or paper clip in a top corner, if the corner is empty."""
    h, w = page.shape[:2]
    length = max(6.0, 45 * _scale(page))
    x = w * 0.04 if p["left"] else w * 0.96 - length
    y = h * 0.025
    layer = np.zeros((h, w), np.uint8)
    cv2.line(layer, (int(x), int(y + length * 0.5)), (int(x + length), int(y)), 1, max(2, round(6 * _scale(page))))
    where = layer.astype(bool)
    if (where & ink_mask(page)).any():
        return page
    out = page.copy()
    out[where] = 90.0
    return out


def cut_edge(page: np.ndarray, p: Params, gen: np.random.Generator) -> np.ndarray:
    """One side of the sheet falls outside the frame: the page shifts by at most its blank margin there."""
    busy = ink_mask(page, grow=2)
    side = p["side"]                                      # 0 top, 1 bottom, 2 left, 3 right
    lines = busy.any(axis=1 if side < 2 else 0)
    if side % 2:
        lines = lines[::-1]
    margin = int(np.argmax(lines)) if lines.any() else 0
    shift = int(min(margin * 0.8, p["share"] * len(lines)))
    if shift < 2:
        return page
    out = np.full_like(page, p["ground"])
    h, w = page.shape[:2]
    if side == 0:
        out[:h - shift] = page[shift:]
    elif side == 1:
        out[shift:] = page[:h - shift]
    elif side == 2:
        out[:, :w - shift] = page[:, shift:]
    else:
        out[:, shift:] = page[:, :w - shift]
    return out


def finger(page: np.ndarray, p: Params, gen: np.random.Generator) -> np.ndarray:
    """A thumb coming in from the left or right edge, only as far as the margin is empty."""
    h, w = page.shape[:2]
    busy = ink_mask(page)
    half_height = max(4, round(0.04 * max(h, w)))
    for reach in (0.09, 0.06, 0.035):
        for y in p["heights"]:
            layer = np.zeros((h, w), np.uint8)
            centre = (0 if p["left"] else w - 1, round(y * h))
            cv2.ellipse(layer, centre, (max(3, round(reach * w)), half_height), 0, 0, 360, 1, -1)
            where = layer.astype(bool)
            if (where & busy).any():
                continue
            soft = cv2.GaussianBlur(layer.astype(np.float32), (0, 0), max(0.5, 3 * _scale(page)))[..., None]
            return page * (1 - soft) + soft * np.array(p["skin"], np.float32)
    return page


EFFECTS: dict[str, Callable[[np.ndarray, Params, np.random.Generator], np.ndarray]] = {
    fn.__name__: fn for fn in (
        fold, crumple, curl, corner_lift, book,
        shadow, low_light, uneven_light, glare, color_cast, defocus, motion_blur, sensor_noise,
        speckle, texture, bleed_through, roller_streaks, ink, threshold, dither, fax_lines, faded, photocopy,
        jpeg, messaging, moire, pixel_grid,
        watermark, stamp, pen_stroke, staple, cut_edge, finger)
}


# ---- the camera: where the sheet lies and from what angle it is photographed --------------------------------

def desk(size: tuple[int, int], p: Params, gen: np.random.Generator) -> np.ndarray:
    """The surface under the sheet (width, height): a colour with grain, and a few objects lying around."""
    w, h = size
    out = np.empty((h, w, 3), np.float32)
    out[:] = np.array(p["colour"], np.float32)
    out *= (1 + 0.12 * _field((h, w), p["grain"], gen))[..., None]
    for cx, cy, rw, rh, colour in p["clutter"]:
        box = cv2.boxPoints(((cx * w, cy * h), (rw * w, rh * h), cx * 180))
        cv2.fillConvexPoly(out, box.astype(np.int32), tuple(float(c) for c in colour))
    return _clip(out)


def photograph(sheet: np.ndarray, mask: np.ndarray, ground: np.ndarray, corners: list) -> np.ndarray:
    """Lays `sheet` (with its `mask`) on `ground` (a larger or equal canvas, centred) and tilts the camera: every
    canvas corner moves INWARD by the given fraction, so nothing of the sheet leaves the frame."""
    height, width = ground.shape[:2]
    h, w = sheet.shape[:2]
    top, left = (height - h) // 2, (width - w) // 2
    placed = np.zeros_like(ground)
    placed[top:top + h, left:left + w] = sheet
    alpha = np.zeros((height, width), np.float32)
    alpha[top:top + h, left:left + w] = mask
    source = np.array([[0, 0], [width, 0], [width, height], [0, height]], np.float32)
    signs = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]], np.float32)
    target = source + signs * np.array(corners, np.float32) * np.array([width, height], np.float32)
    matrix = cv2.getPerspectiveTransform(source, target.astype(np.float32))
    placed = cv2.warpPerspective(placed, matrix, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    alpha = cv2.warpPerspective(alpha, matrix, (width, height), flags=cv2.INTER_LINEAR)[..., None]
    return placed * alpha + ground * (1 - alpha)
