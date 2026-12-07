"""Synthetic degradation: deterministic per seed, sizes predicted exactly, the upright turn is consistent."""
import random

import numpy as np
import pytest
from PIL import Image

from train.augment.degrade import degrade, degraded_size, draw, level_for, rotated_size, upright_turn


def _page(w=120, h=80):
    img = Image.new("RGB", (w, h), (255, 255, 255))
    for y in range(10, h - 10, 12):
        for x in range(10, w - 30):
            img.putpixel((x, y), (0, 0, 0))
    return img


@pytest.mark.parametrize("angle", [0, 3.5, 17, 45, 90, 135, 180, 270, 301.2])
@pytest.mark.parametrize("size", [(120, 80), (64, 200), (333, 97)])
def test_predicted_size_matches_the_real_rotation(angle, size):
    w, h = size
    img = Image.new("RGB", size, (255, 255, 255))
    from train.augment.degrade import _turn
    assert _turn(img, angle).size == rotated_size(w, h, angle)


def test_same_seed_same_degradation_and_different_seed_differs():
    a, info_a = degrade(_page(), random.Random("7:0:3"), "strong")
    b, info_b = degrade(_page(), random.Random("7:0:3"), "strong")
    assert info_a == info_b and a.tobytes() == b.tobytes()
    assert any(degrade(_page(), random.Random(s), "strong")[1] != info_a for s in ("8", "9", "10"))


def test_size_prediction_holds_for_every_level():
    for level in ("off", "soft", "strong"):
        for seed in range(12):
            out, info = degrade(_page(), random.Random(seed), level)
            assert out.size == degraded_size(120, 80, info), (level, seed, info)
            assert out.mode == "RGB"


def test_off_leaves_the_page_untouched():
    page = _page()
    out, info = degrade(page, random.Random(1), "off")
    assert info["angle"] == 0 and info["noise"] == 0 and info["blur"] == 0 and info["jpeg"] == 100
    assert out.tobytes() == page.tobytes()


def test_upright_turn_undoes_the_applied_turn():
    for angle in (0, 90, 180, 270, 33.3):
        info = {"angle": angle}
        assert (angle + upright_turn(info)) % 360 == pytest.approx(0, abs=1e-6) or \
            (angle + upright_turn(info)) % 360 == pytest.approx(360, abs=1e-6)
    assert upright_turn({"angle": 90}) == 270


def test_quarter_turns_are_exact_and_strong_draws_cover_them():
    rng = random.Random(0)
    angles = {draw(rng, level_for("strong"))["angle"] for _ in range(400)}
    assert {90.0, 180.0, 270.0} <= angles
    assert all(0 <= a < 360 for a in angles)


def test_soft_keeps_small_skew_only():
    rng = random.Random(5)
    for _ in range(200):
        p = draw(rng, level_for("soft"))
        assert min(p["angle"], 360 - p["angle"]) <= 4.0 + 1e-6


def test_a_plan_made_from_the_seed_alone_predicts_every_rendered_size():
    from train.augment.degrade import plan_example, render
    for seed in range(40):
        pages = [_page(90 + seed, 60), _page(50, 130)]
        plan = plan_example(random.Random(f"s:{seed}"), "strong", len(pages), p=1.0)
        for image, info in zip(pages, plan):
            assert render(image, info).size == degraded_size(image.width, image.height, info)


def test_plan_is_none_when_the_example_is_left_clean_and_deterministic_otherwise():
    from train.augment.degrade import plan_example
    assert plan_example(random.Random(1), "soft", 1, p=0.0) is None
    a = plan_example(random.Random("x"), "soft", 2, p=1.0)
    assert a == plan_example(random.Random("x"), "soft", 2, p=1.0)


def test_dataset_planning_sees_the_same_sizes_as_the_degraded_items(tmp_path):
    """length_of predicts the page sizes from headers and the seed; __getitem__ must return exactly those sizes."""
    import json

    from train.examples.dataset import DocumentDataset
    from train.processors import DatasetProcessor
    from tests.test_derive import _record
    record = _record()
    rel = record["images"][0]
    (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (90, 60), (255, 255, 255)).save(tmp_path / rel)
    rows = [dict(record, id=f"doc:{i}") for i in range(3)]
    (tmp_path / "train.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    ds = DocumentDataset(tmp_path, "train", DatasetProcessor(preset="structured"), augment="strong", augment_p=1.0)
    rotated_seen = False
    for index in range(len(ds)):
        item = ds[(0, index)]
        assert "augment" in item
        planned = ds.length_of(0, index, lambda sz, p, l: sum(w * h for w, h in sz))
        assert planned == sum(im.width * im.height for im in item["images"])
        rotated_seen |= item["images"][0].size != (90, 60)
    assert rotated_seen


def test_augment_p_is_the_share_of_examples_that_get_degraded(tmp_path):
    import json

    from train.examples.dataset import DocumentDataset
    from train.processors import DatasetProcessor
    from tests.test_derive import _record
    record = _record()
    rel = record["images"][0]
    (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (40, 30), (255, 255, 255)).save(tmp_path / rel)
    (tmp_path / "train.jsonl").write_text("\n".join(json.dumps(dict(record, id=f"doc:{i}")) for i in range(10)))
    for share in (0.0, 0.2, 1.0):
        ds = DocumentDataset(tmp_path, "train", DatasetProcessor(preset="structured"), samples_per_document=60,
                             augment="soft", augment_p=share)
        degraded = sum("augment" in ds[(0, i)] for i in range(len(ds)))
        assert abs(degraded / len(ds) - share) < 0.06, (share, degraded / len(ds))


def _striped_page():
    from PIL import Image
    page = Image.new("RGB", (400, 80), "white")
    for x in range(20, 380, 8):
        page.paste((0, 0, 0), (x, 30, x + 3, 50))                      # strokes of text 20 px tall
    return page


def test_damage_keeps_the_size_is_repeatable_and_grows_with_the_severity():
    import random

    import numpy as np
    from train.augment.degrade import SEVERITIES, damage
    page = _striped_page()
    errors = {}
    for severity in SEVERITIES:
        outs = [damage(page, random.Random(seed), severity, 20) for seed in range(8)]
        assert all(o.size == page.size and o.mode == "RGB" for o in outs)
        assert outs[0].tobytes() == damage(page, random.Random(0), severity, 20).tobytes()
        assert outs[0].tobytes() != outs[1].tobytes()                  # random from sample to sample
        errors[severity] = np.mean([np.abs(np.asarray(o, float) - np.asarray(page, float)).mean() for o in outs])
    assert 0 < errors["mild"] < errors["medium"] < errors["severe"]


def test_damage_never_enlarges_small_text_and_refuses_unknown_severities(monkeypatch):
    import random

    import pytest
    from PIL import Image
    from train.augment.degrade import damage
    sizes = []
    original = Image.Image.resize
    monkeypatch.setattr(Image.Image, "resize", lambda self, size, *a, **k: sizes.append(size) or original(self, size, *a, **k))
    damage(_striped_page(), random.Random(0), "mild", 6)               # already smaller than the mild height
    assert sizes and set(sizes) == {(400, 80)}
    with pytest.raises(ValueError):
        damage(_striped_page(), random.Random(0), "ruined", 20)


# ---- the `real` level -------------------------------------------------------------------------------------

REAL = ["real:phone", "real:scan", "real:fax", "real:messaging", "real:screen", "real:turned"]


def _text_page(w=420, h=560, margin=60):
    from PIL import ImageDraw
    page = Image.new("RGB", (w, h), "white")
    draw = ImageDraw.Draw(page)
    for y in range(margin, h - margin, 16):
        draw.rectangle((margin, y, w - margin, y + 7), fill="black")
    return page


@pytest.mark.parametrize("level", REAL)
def test_real_scenarios_are_deterministic_and_their_size_is_predicted(level):
    for seed in range(12):
        page = _text_page(300 + 7 * seed, 260)
        out, info = degrade(page, random.Random(seed), level)
        again, same = degrade(page, random.Random(seed), level)
        assert info == same and out.tobytes() == again.tobytes()
        assert out.size == degraded_size(page.width, page.height, info), (level, seed, info)
        assert out.mode == "RGB" and info["scenario"] == level.split(":")[1]


def test_real_draws_every_scenario_and_quarter_turns():
    rng = random.Random(0)
    drawn = [draw(rng, level_for("real")) for _ in range(1500)]
    assert {d["scenario"] for d in drawn} == {"phone", "scan", "fax", "messaging", "screen"}
    near_quarter = sum(min(abs((d["angle"] - q + 180) % 360 - 180) for q in (90, 180, 270)) <= 15 for d in drawn)
    assert 0.25 < near_quarter / len(drawn) < 0.35


def test_every_effect_is_drawn_by_some_scenario_and_runs_on_tiny_and_odd_pages():
    from train.augment.effects import EFFECTS
    rng = random.Random(1)
    steps = {}
    for _ in range(3000):
        for _stage, name, params in draw(rng, level_for("real"))["effects"]:
            steps.setdefault(name, params)
    assert set(steps) == set(EFFECTS)
    for size in ((40, 30), (9, 200), (640, 480)):
        for name, params in steps.items():
            page = np.full((size[1], size[0], 3), 240, np.float32)
            out = EFFECTS[name](page, params, np.random.default_rng(0))
            assert out.shape == page.shape and np.isfinite(out).all(), (name, size)


@pytest.mark.parametrize("name,params", [
    ("finger", {"left": True, "heights": [0.3, 0.5, 0.7], "skin": (190, 135, 100)}),
    ("finger", {"left": False, "heights": [0.5], "skin": (190, 135, 100)}),
    ("pen_stroke", {"colour": (20, 40, 150)}),
    ("staple", {"left": True}),
])
def test_opaque_objects_never_cover_ink(name, params):
    from train.augment.effects import EFFECTS
    for margin in (4, 25, 60):
        page = np.asarray(_text_page(margin=margin), np.float32)
        for seed in range(5):
            out = EFFECTS[name](page, params, np.random.default_rng(seed))
            text = page[..., 0] < 128
            assert (out[text] < 128).all(), (name, margin, seed)


def test_a_cut_edge_removes_only_blank_margin():
    from train.augment.effects import cut_edge
    page = np.asarray(_text_page(), np.float32)
    ink = int((page[..., 0] < 128).sum())
    for side in range(4):
        out = cut_edge(page, {"side": side, "share": 0.5, "ground": 200.0}, np.random.default_rng(0))
        assert int((out[..., 0] < 128).sum()) == ink and not np.array_equal(out, page)


def test_warps_keep_content_inside_the_frame():
    """A frame drawn right at the border is still there, whole, after every paper warp."""
    from PIL import ImageDraw
    from train.augment.effects import EFFECTS
    page = Image.new("RGB", (400, 500), "white")
    ImageDraw.Draw(page).rectangle((0, 0, 399, 499), outline="black", width=6)
    page = np.asarray(page, np.float32)
    for name, params in [("fold", {"creases": [[0.5, False]], "shade": 0.2, "kink": 8}),
                         ("crumple", {"amp": 7, "cells": 12, "shade": 0.18}), ("curl", {"amp": 0.025, "shade": 0.2}),
                         ("curl", {"amp": -0.025, "shade": 0.2}), ("book", {"left": True, "amp": 0.04, "shade": 0.4}),
                         ("corner_lift", {"corner": [0.0, 0.0], "amp": 40, "shade": 0.3})]:
        out = EFFECTS[name](page, params, np.random.default_rng(0))[..., 0]
        dark = out < 100
        assert dark[:, 100:300].any(axis=0).all() and dark[100:400].any(axis=1).all(), name


def test_marks_are_left_out_of_transcription_examples(tmp_path):
    from train.augment.degrade import MARKS, plan_example, without_effects
    marked = 0
    for seed in range(60):
        plan = plan_example(random.Random(seed), "real:scan", 2, p=1.0)
        marked += any(s[1] in MARKS for info in plan for s in info["effects"])
        assert not any(s[1] in MARKS for info in without_effects(plan, MARKS) for s in info["effects"])
    assert marked
    soft = plan_example(random.Random(1), "soft", 1, p=1.0)
    assert without_effects(soft, MARKS) == soft
