"""One way to open a page image, for the labeller and for training, so both see the page the same way:

  * a phone photo is turned by its EXIF orientation tag (otherwise it loads sideways while its label says upright);
  * transparent areas become white paper (a plain RGB conversion turns them black, hiding black text).
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageOps

ORIENTATION = 0x0112


def _orientation(image: Image.Image) -> int:
    """The EXIF orientation (1 = as stored). A PNG without EXIF in its header is not decoded just to look for it."""
    if image.format == "PNG" and "exif" not in image.info:
        return 1
    return image.getexif().get(ORIENTATION, 1)


def needs_normalising(image: Image.Image) -> bool:
    return _orientation(image) != 1 or image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info


def upright_rgb(image: Image.Image) -> Image.Image:
    """The image as a person sees it: RGB, turned by its EXIF tag, transparency on white."""
    if _orientation(image) != 1:
        image = ImageOps.exif_transpose(image)
    if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
        rgba = image.convert("RGBA")
        image = Image.alpha_composite(Image.new("RGBA", rgba.size, (255, 255, 255, 255)), rgba)
    return image.convert("RGB")


def load_page(path: str | Path) -> Image.Image:
    with Image.open(path) as image:
        return upright_rgb(image)


def page_size(path: str | Path) -> tuple[int, int]:
    """(width, height) of `load_page(path)`, from the file header without decoding the pixels."""
    with Image.open(path) as image:
        width, height = image.size
        # TIFF: Pillow already reports the turned size
        turned = image.format != "TIFF" and _orientation(image) in (5, 6, 7, 8)
    return (height, width) if turned else (width, height)
