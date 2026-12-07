import pytest
from PIL import Image

from corpus.images import ORIENTATION, load_page, needs_normalising, page_size


def _save(path, orientation):
    page = Image.new("RGB", (60, 40), "white")
    page.paste((0, 0, 0), (0, 0, 20, 10))                        # a mark in the stored top-left corner
    exif = Image.Exif()
    exif[ORIENTATION] = orientation
    page.save(path, exif=exif)


@pytest.mark.parametrize("suffix", ["jpg", "png", "webp", "tif"])
@pytest.mark.parametrize("orientation", [1, 3, 6, 8])
def test_exif_orientation_is_applied_and_the_header_size_matches(tmp_path, suffix, orientation):
    path = tmp_path / f"p.{suffix}"
    _save(path, orientation)
    page = load_page(path)
    assert page_size(path) == page.size == ((40, 60) if orientation in (6, 8) else (60, 40))
    corner = {1: (2, 2), 3: (57, 37), 6: (37, 2), 8: (2, 57)}[orientation]
    assert page.getpixel(corner)[0] < 80


def test_transparent_areas_become_white_paper(tmp_path):
    path = tmp_path / "p.png"
    page = Image.new("RGBA", (30, 30), (0, 0, 0, 0))
    page.paste((0, 0, 0, 255), (5, 5, 10, 10))
    page.save(path)
    out = load_page(path)
    assert out.getpixel((20, 20)) == (255, 255, 255) and out.getpixel((7, 7)) == (0, 0, 0)
    with Image.open(path) as image:
        assert needs_normalising(image)
