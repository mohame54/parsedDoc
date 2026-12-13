import json

from PIL import Image

from train.evaluation.show import differences, load, render_html, render_text


def _row(**kw):
    return {"id": "d#extract_to_schema0", "task": "extract_to_schema", "score": 0.5, "images": ["p.png"],
            "prompt": "Extract... JSON Schema:\n{}", "reference": json.dumps({"a": "1", "b": "2"}),
            "prediction": json.dumps({"a": "1", "b": "9", "c": "x"}), **kw}


def test_differences_name_wrong_missing_and_extra():
    out = differences(_row()["prediction"], _row()["reference"])
    assert any("b: expected '2', got '9'" in d for d in out) and any(d.startswith("c: not in the reference") for d in out)
    assert "not valid JSON" in differences("not json", _row()["reference"])[0]
    assert differences("x", "plain text") == []


def test_renders_text_and_html_with_and_without_images(tmp_path):
    Image.new("RGB", (40, 30), "white").save(tmp_path / "p.png")
    path = tmp_path / "g.jsonl"
    path.write_text(json.dumps(_row()) + "\n" + json.dumps(_row(id="o", task="ocr", reference="hi", prediction="hi")) + "\n")
    rows = load(path)
    assert "--- request ---" in render_text(rows) and "expected '2'" in render_text(rows)
    page = render_html(rows, tmp_path)
    assert "data:image/jpeg;base64," in page and "Reference" in page
    assert "page image not found" in render_html(rows, None)
    assert load(path, task="ocr")[0]["id"] == "o" and load(path, worst_first=True, limit=1)
    old = {k: v for k, v in _row().items() if k not in ("prompt", "images")}
    assert "not stored" in render_text([old])


def test_a_value_that_means_the_same_is_not_listed_and_a_partial_one_shows_its_credit():
    ref = '{"date": "1984-07-09", "name": "Fran Brock", "total": "10"}'
    pred = '{"date": "7/ 9/ 84", "name": "Fran Brook", "total": "99"}'
    out = differences(pred, ref)
    assert not any(d.startswith("date") for d in out)
    assert any("name" in d and "credit 0." in d for d in out) and any(d.startswith("total") and "credit 0.00" in d for d in out)


def test_the_card_says_when_an_answer_was_cut_off_or_scored_by_edit_distance():
    from train.evaluation.show import badges
    text = badges({"cut_off": True, "scored_by": "edit_distance", "similarity": 0.42})
    assert "cut off" in text and "edit distance (0.42)" in text and badges({"cut_off": False}) == ""
