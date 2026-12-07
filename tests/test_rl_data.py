"""RL examples: masks change only their box, readable values are never marked unreadable, labels validate against the
wrapped schema, and the rotation recorded is the one applied."""
import json
import random

import pytest
from PIL import Image

from train.augment.degrade import upright_turn
from train.evaluation.scoring import schema_from_prompt, schema_score
from train.rl.data import MASKS, build_example, localise, mask_region

SCHEMA = {"type": "object", "properties": {"name": {"type": ["string", "null"]},
                                           "date": {"type": ["string", "null"]},
                                           "total": {"type": ["number", "null"]}},
          "required": ["name", "date", "total"], "additionalProperties": False}
REF = {"name": "Ana Lopez", "date": "2017-06-30", "total": 12.5}
LINES = [{"text": "Ana Lopez", "box_px": [20, 20, 160, 44]},
         {"text": "2017-06-30", "box_px": [20, 70, 160, 94]},
         {"text": "12.5", "box_px": [20, 120, 80, 144]}]
BASE_PROMPT = "Extract the data. Use null when unreadable.\n\nJSON Schema:\n" + json.dumps(SCHEMA)


def page():
    return Image.new("RGB", (300, 200), (255, 255, 255))


def base(**kw):
    return dict({"id": "doc:1", "prompt": BASE_PROMPT, "label": json.dumps(REF), "images": [page()]}, **kw)


def text_lines(image):
    return LINES


def no_text(image):
    return ""


@pytest.mark.parametrize("kind", MASKS)
def test_a_mask_changes_only_its_box(kind):
    box = [40, 40, 120, 80]
    src = Image.new("RGB", (300, 200), (255, 255, 255))
    from PIL import ImageDraw
    draw = ImageDraw.Draw(src)
    for y in range(0, 200, 6):                       # text-like stripes, so blur and downscale have something to change
        draw.line([(0, y), (300, y)], fill=(0, 0, 0))
    out = mask_region(src, box, kind, random.Random(1))
    changed = [(x, y) for x in range(300) for y in range(200) if out.getpixel((x, y)) != src.getpixel((x, y))]
    assert changed, kind
    assert all(40 <= x < 120 and 40 <= y < 80 for x, y in changed), kind


def test_localise_finds_readable_values_and_skips_null_and_short_ones():
    found = localise({"name": "Ana Lopez", "date": "2017-06-30", "gap": None, "tiny": "ab"}, LINES)
    assert set(found) == {"name", "date"} and found["name"] == [20, 20, 160, 44]


def test_a_readable_value_is_never_marked_unreadable():
    ex = build_example(base(), random.Random(0), text_lines, lambda img: "Ana Lopez 2017-06-30 12.5",
                       level="off", p_degrade=0.0)
    assert set(ex["states"].values()) == {"answerable"} and ex["tags"] == {}


def test_masked_fields_are_marked_and_the_label_validates_against_the_wrapped_schema():
    masked_seen = set()
    for seed in range(12):
        ex = build_example(base(), random.Random(seed), text_lines, no_text, level="off", p_degrade=0.0, p_clean=0.0)
        masked = [p for p, s in ex["states"].items() if s != "answerable"]
        masked_seen |= set(masked)
        assert set(masked) <= set(REF) and all(p in ex["tags"] for p in masked)
        schema = schema_from_prompt(ex["prompt"])
        assert schema_score(json.loads(ex["label"]), schema) == 1.0
        assert json.loads(ex["reference"]) == REF          # the plain reference is never changed
    assert masked_seen == set(REF), "over the seeds every field gets masked at least once"


def test_the_upright_turn_is_the_one_applied(tmp_path):
    ex = build_example(base(), random.Random(3), text_lines, no_text, level="strong", p_degrade=1.0)
    assert ex["upright"] == upright_turn(ex["degradation"][0])
    answer = json.loads(ex["label"])
    if ex["spec"] and ex["spec"]["rotation_key"]:
        assert answer[ex["spec"]["rotation_key"]] == ex["upright"]


def test_eligible_limits_which_fields_may_be_masked():
    for seed in range(20):
        ex = build_example(base(), random.Random(seed), text_lines, no_text, level="off", p_degrade=0.0,
                           eligible={"total"})
        assert {p for p, s in ex["states"].items() if s != "answerable"} <= {"total"}


def test_multi_page_examples_are_refused_in_v1():
    with pytest.raises(ValueError):
        build_example(base(images=[page(), page()]), random.Random(0), text_lines, no_text)


def test_the_same_seed_gives_the_same_example():
    a = build_example(base(), random.Random("s"), text_lines, no_text)
    b = build_example(base(), random.Random("s"), text_lines, no_text)
    assert a["prompt"] == b["prompt"] and a["label"] == b["label"] and a["states"] == b["states"]
    assert a["images"][0].tobytes() == b["images"][0].tobytes()


def test_rapidocr_reads_a_rendered_line_and_gives_its_box():
    from PIL import ImageDraw, ImageFont

    from train.rl.data import rapidocr_lines
    img = Image.new("RGB", (400, 120), "white")
    try:
        font = ImageFont.load_default(size=28)
    except TypeError:
        font = ImageFont.load_default()
    ImageDraw.Draw(img).text((20, 30), "Ana Lopez 12.5", fill="black", font=font)
    lines = rapidocr_lines(img)
    assert any("Lopez" in line["text"] for line in lines)
    x0, y0, x1, y1 = next(line["box_px"] for line in lines if "Lopez" in line["text"])
    assert 0 <= x0 < x1 <= 400 and 0 <= y0 < y1 <= 120


def test_p_clean_leaves_the_fields_unmasked():
    for seed in range(15):
        ex = build_example(base(), random.Random(seed), text_lines, no_text, level="off", p_degrade=0.0, p_clean=1.0)
        assert set(ex["states"].values()) == {"answerable"}


# ---- the OCR guards ----------------------------------------------------------------------------------------

import collections

from PIL import ImageChops, ImageDraw

from train.rl.data import localise as _localise, still_readable


def striped_page():
    """A page with a black stripe in every field's box, so a mask changes pixels there (blur included)."""
    img = page()
    draw = ImageDraw.Draw(img)
    for line in LINES:
        x0, y0, x1, y1 = line["box_px"]
        draw.rectangle((x0 + 4, y0 + 6, x1 - 4, y1 - 6), fill=(0, 0, 0))
    return img


def reads(image):
    """A pixel-level fake OCR: a line is read when its box is exactly as drawn (not masked)."""
    original = striped_page()
    out = []
    for line in LINES:
        box = tuple(int(v) for v in line["box_px"])
        if ImageChops.difference(image.crop(box), original.crop(box)).getbbox() is None:
            out.append(line["text"])
    return " ".join(out)


def striped_base():
    return base(images=[striped_page()])


def test_a_value_found_in_two_places_is_not_localised():
    stats = collections.Counter()
    lines = [{"text": "Date 2017-06-30", "box_px": [0, 0, 50, 10]}, {"text": "Paid 2017-06-30", "box_px": [0, 20, 50, 30]},
             {"text": "Ana Lopez", "box_px": [0, 40, 50, 50]}]
    found = _localise({"date": "2017-06-30", "name": "Ana Lopez"}, lines, stats)
    assert set(found) == {"name"} and stats["ambiguous"] == 1 and stats["localised"] == 1


def test_a_value_inside_a_longer_token_is_not_a_match():
    lines = [{"text": "Invoice 1100", "box_px": [0, 0, 50, 10]}, {"text": "Total 100", "box_px": [0, 20, 50, 30]}]
    assert _localise({"a": "100"}, lines) == {"a": [0, 20, 50, 30]}
    assert _localise({"a": "100"}, lines[:1]) == {}


def test_the_text_as_printed_is_what_gets_searched_for():
    lines = [{"text": "Date: 6/30/17", "box_px": [20, 70, 160, 94]}, {"text": "Ana Lopez", "box_px": [20, 20, 160, 44]},
             {"text": "12.5", "box_px": [20, 120, 80, 144]}]
    for seed in range(40):
        ex = build_example(striped_base(), random.Random(seed), lambda im: lines, reads, level="off", p_degrade=0.0,
                           p_clean=0.0, eligible={"date": "6/30/17", "name": "Ana Lopez", "total": "12.5"})
        if any(p == "date" and s != "answerable" for p, s in ex["states"].items()):
            return
    pytest.fail("the date (printed 6/30/17, labelled 2017-06-30) was never masked")


def test_a_value_readable_before_the_turn_is_not_marked_unreadable():
    calls = []

    def ocr(image):
        calls.append(image.size)
        return "Ana Lopez 2017-06-30 12.5" if len(calls) == 1 else ""      # only the masked, unturned page reads fine

    for seed in range(15):
        calls.clear()
        ex = build_example(base(), random.Random(seed), text_lines, ocr, level="strong", p_degrade=1.0, p_clean=0.0,
                           p_page=0.0)                                     # page damage has its own rule
        assert set(ex["states"].values()) == {"answerable"}


def test_ocr_that_cannot_read_the_page_downgrades_unreadable_to_partial():
    stats = collections.Counter()
    for seed in range(30):
        ex = build_example(base(), random.Random(seed), text_lines, no_text, level="off", p_degrade=0.0, p_clean=0.0,
                           stats=stats)
        assert "must_abstain" not in ex["states"].values()               # blind OCR vouches for nothing
    assert stats["blind_examples"] > 0 and stats["downgraded_blind"] > 0


def test_ocr_that_reads_the_unmasked_fields_lets_unreadable_labels_stand():
    stats = collections.Counter()
    seen = set()
    for seed in range(60):
        ex = build_example(striped_base(), random.Random(seed), text_lines, reads, level="off", p_degrade=0.0,
                           p_clean=0.0, stats=stats)
        seen |= set(ex["states"].values())
    assert "must_abstain" in seen and stats["flipped_readable"] >= 0


def test_near_matching_forgives_one_garbled_character_but_not_short_values():
    assert still_readable("Ana Lopez", ["total ana lopes due"])
    assert not still_readable("Ana Lopez", ["total john smith due"])
    assert still_readable("12.5", ["x 12.5 y"]) and not still_readable("12.5", ["x 12.6 y"])
    assert not still_readable("", ["anything"])


def _only(monkeypatch, kind):
    """Every mask drawn is `kind`."""
    monkeypatch.setattr("train.rl.data._pick_mask", lambda rng: kind)


def _build(text, **kw):
    """The first seed that masks at least one field."""
    options = {"level": "off", "p_degrade": 0.0, "p_clean": 0.0, **kw}
    for seed in range(40):
        stats = collections.Counter()
        ex = build_example(base(), random.Random(seed), text_lines, text, stats=stats, **options)
        if stats["masked"]:
            return ex, stats
    raise AssertionError("no seed masked a field")


ALL_TEXT = "Ana Lopez 2017-06-30 12.5"


def _reads_everything(image):
    return ALL_TEXT


@pytest.mark.parametrize("kind, state", [("medium", "partial"), ("severe", "partial"), ("mild", "partial"),
                                         ("bar", "partial")])
def test_what_ocr_cannot_read_on_a_blind_page_is_never_penalised(monkeypatch, kind, state):
    _only(monkeypatch, kind)
    ex, _ = _build(text=no_text)                       # OCR reads nothing, so it cannot vouch for the page
    assert {s for s in ex["states"].values() if s != "answerable"} == {state}


@pytest.mark.parametrize("kind", ["mild", "medium", "severe"])
def test_a_damaged_value_ocr_still_reads_stays_answerable(monkeypatch, kind):
    _only(monkeypatch, kind)
    ex, _ = _build(text=_reads_everything)
    assert set(ex["states"].values()) == {"answerable"} and ex["tags"] == {}


@pytest.mark.parametrize("kind, state", [("mild", "partial"), ("medium", "partial"), ("severe", "must_abstain")])
def test_each_severity_gets_its_label_when_ocr_reads_the_rest_of_the_page(monkeypatch, kind, state):
    import train.rl.data as rl_data
    _only(monkeypatch, kind)
    real = rl_data.still_readable
    # three located fields; OCR reads every one of them except the name
    monkeypatch.setattr(rl_data, "localise", lambda needles, lines, stats=None: {p: [20, 20, 160, 44] for p in needles})
    monkeypatch.setattr(rl_data, "still_readable", lambda value, texts: str(value).lower() != "ana lopez" and real(value, texts))
    for seed in range(100):
        stats = collections.Counter()
        ex = build_example(base(), random.Random(seed), text_lines, _reads_everything, level="off", p_degrade=0.0,
                           p_clean=0.0, stats=stats)
        if stats["masked"] == 1 and ex["states"]["name"] != "answerable":
            break
    assert ex["states"]["name"] == state and ex["tags"] == {"name": "blurry"}


def test_page_damage_turns_what_it_destroys_into_partial_and_replaces_the_blur_and_noise():
    ex = build_example(base(), random.Random(1), text_lines, no_text, level="strong", p_degrade=1.0, p_clean=1.0,
                       p_page=1.0)
    assert ex["page_damage"] in ("mild", "medium")
    assert set(ex["states"].values()) == {"partial"} and set(ex["tags"].values()) == {"blurry"}
    assert (ex["degradation"][0]["noise"], ex["degradation"][0]["blur"], ex["degradation"][0]["jpeg"]) == (0.0, 0.0, 100)
    kept = build_example(base(), random.Random(1), text_lines, _reads_everything, level="strong", p_degrade=1.0,
                         p_clean=1.0, p_page=1.0)
    assert set(kept["states"].values()) == {"answerable"}


def test_pages_that_are_not_degraded_are_never_damaged():
    for options in ({"level": "off", "p_degrade": 1.0}, {"level": "strong", "p_degrade": 0.0}):
        ex = build_example(base(), random.Random(0), text_lines, no_text, p_page=1.0, **options)
        assert ex["page_damage"] is None


def test_the_mask_shares_cover_every_mask():
    from train.rl.data import MASK_STATE, MASK_TAG, MASK_WEIGHTS, _pick_mask
    assert len(MASK_WEIGHTS) == len(MASKS) and sum(MASK_WEIGHTS) == pytest.approx(1.0)
    assert set(MASK_STATE) == set(MASK_TAG) == set(MASKS)
    rng = random.Random(0)
    drawn = collections.Counter(_pick_mask(rng) for _ in range(4000))
    assert drawn["mild"] > drawn["severe"] > drawn["bar"] > 0



def test_a_hidden_total_that_the_visible_amounts_add_up_to_is_inferable():
    from train.rl.data import inferable, visible_numbers
    page_text = "SUB-TOTAL  TAX $3,251.89  AMOUNT $36641.00  TIP 5.00"
    assert 36641.0 in visible_numbers([page_text]) and 3251.89 in visible_numbers([page_text])
    assert inferable("39892.89", [page_text])                        # 36641.00 + 3251.89
    assert inferable("33389.11", [page_text])                        # 36641.00 - 3251.89
    assert inferable("39897.89", [page_text])                        # a sum of three parts
    assert not inferable("39892.77", [page_text])                    # not any combination of what is printed
    assert not inferable("6", ["1 2 3 4 5 6"])                       # small numbers are hit by chance: never derivable
    assert not inferable("Ana Lopez", [page_text])


def test_an_option_with_a_box_is_inferable_but_plain_text_is_not():
    from train.rl.data import inferable
    assert inferable("☑winter semester", [""]) and inferable("□ intermediate (b1, b2)", [""])
    assert not inferable("winter semester", [""])


def test_a_hidden_field_that_can_be_worked_out_is_partial_not_must_abstain(monkeypatch):
    import train.rl.data as rl_data
    _only(monkeypatch, "bar")
    monkeypatch.setattr(rl_data, "localise", lambda needles, lines, stats=None: {p: [20, 20, 160, 44] for p in needles})
    visible = "Ana Lopez 2017-06-30 7.0 3.1"                          # nothing visible adds up to the hidden total 12.5
    big = dict(REF, total=1012.5)
    parts = "Ana Lopez 2017-06-30 1000.0 12.5"
    seen = {}
    for label, reference, text in (("derivable", big, parts), ("not", REF, visible)):
        for seed in range(100):
            stats = collections.Counter()
            item = base(label=json.dumps(reference))
            ex = build_example(item, random.Random(seed), text_lines, lambda image, t=text: t.replace("1012.5", ""),
                               level="off", p_degrade=0.0, p_clean=0.0, stats=stats)
            if stats["masked"] == 1 and ex["states"].get("total", "answerable") != "answerable":   # the two others stay controls
                seen[label] = (ex["states"]["total"], stats["downgraded_inferable"])
                break
    assert seen["derivable"] == ("partial", 1)                       # 1000.0 + 12.5 = 1012.5
    assert seen["not"] == ("must_abstain", 0)                        # unknowable: the page holds no parts of it
