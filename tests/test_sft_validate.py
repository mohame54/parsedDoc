"""SFT data gate: an example whose answer is broken, too long, or not on its page is dropped before training."""
import json
import random

from PIL import Image, ImageDraw

from train.rl.validate import (overlapping_pages, page_fingerprint, sft_problems, support_problems, validate_sft)

SCHEMA = {"type": "object", "properties": {
    "invoice_no": {"type": ["string", "null"]}, "date": {"type": ["string", "null"]},
    "total": {"type": ["number", "null"]}, "vendor": {"type": ["string", "null"]},
    "status": {"enum": ["paid", "open"]}, "signed": {"type": ["boolean", "null"]}},
    "required": ["invoice_no", "date", "total", "vendor", "status", "signed"], "additionalProperties": False}
ANSWER = {"invoice_no": "INV-2024-0042", "date": "2017-06-30", "total": 1234.5, "vendor": "Acme Trading Ltd",
          "status": "paid", "signed": True}
PAGE = ["ACME TRADING LTD Invoice No. INV-2024-0042 Date: 30 June 2017", "Total due $ 1,234.50 Thank you"]


def example(answer=ANSWER, schema=SCHEMA, task="extract_to_schema", text=None):
    prompt = text if text is not None else f"Extract the data.\n\nJSON Schema:\n{json.dumps(schema)}"
    content = answer if isinstance(answer, str) else json.dumps(answer)
    return {"id": "doc1", "task": task, "images": ["p1.png"],
            "messages": [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]},
                         {"role": "assistant", "content": content}]}


def drops(ex, **kw):
    return {p.kind for p in sft_problems(ex, **kw) if p.level == "drop"}


def test_a_correct_example_whose_values_are_on_the_page_passes():
    assert sft_problems(example(), ocr_texts=PAGE) == []


def test_values_are_found_in_another_spelling_on_the_page():
    # 1234.5 as `$ 1,234.50`, 2017-06-30 as `30 June 2017`, the vendor in capitals; the enum and boolean are skipped
    assert support_problems(ANSWER, PAGE, SCHEMA) == []


def test_a_value_not_on_the_page_is_a_warning_and_most_missing_drops_the_example():
    one = support_problems({**ANSWER, "invoice_no": "INV-2024-0043"}, PAGE, SCHEMA)
    assert {(p.level, p.kind) for p in one} == {("warn", "value_not_on_page")}
    other_page = {**ANSWER, "invoice_no": "INV-9", "date": "2019-01-02", "total": 88.0}
    assert "answer_not_on_page" in drops(example(other_page), ocr_texts=PAGE)


def test_broken_answers_are_dropped():
    assert drops(example("")) == {"empty_answer"}
    assert drops(example('Here it is: {"total": 1}')) == {"answer_not_json"}
    assert "reference_type" in drops(example({**ANSWER, "total": 1234}))
    assert "reference_breaks_schema" in drops(example({**ANSWER, "status": "Paid"}))
    assert "impossible_date" in drops(example({**ANSWER, "date": "2094-06-30"}))
    assert "no_schema_in_prompt" in drops(example(text="Extract the data."))


def test_an_answer_longer_than_the_budget_is_dropped():
    count = lambda text: len(text.split())                                   # noqa: E731
    assert "answer_too_long" in drops(example(), count_tokens=count, max_answer_tokens=5)
    assert "answer_too_long" not in drops(example(), count_tokens=count, max_answer_tokens=500)


def test_other_tasks_need_only_a_clean_answer():
    assert sft_problems(example("Total due 1,234.50", task="ocr")) == []
    assert drops(example("Tot\ufffdl", task="ocr")) == {"garbled_text"}


def test_validate_sft_splits_and_reports():
    good, bad = example(), example({**ANSWER, "total": 1234})
    kept, dropped, report = validate_sft([good, bad], ocr_texts=lambda ex: PAGE)
    assert kept == [good] and dropped == [bad] and report["drop"] == {"reference_type": 1}


def _page(text, seed=0):
    image = Image.new("RGB", (400, 520), "white")
    draw = ImageDraw.Draw(image)
    for i, line in enumerate(text):
        draw.rectangle((30, 40 + 60 * i, 30 + 9 * len(line), 70 + 60 * i), fill="black")
    return image


def test_the_same_page_in_training_and_evaluation_is_found_after_a_rescan():
    page = _page(["Invoice INV-2024-0042", "Total 1,234.50", "Acme"])
    rescan = page.resize((380, 500)).resize((400, 520))
    rng = random.Random(0)
    noisy = rescan.copy()
    for _ in range(400):                                                       # specks of scanner noise
        noisy.putpixel((rng.randrange(400), rng.randrange(520)), (0, 0, 0))
    other = _page(["Receipt 77", "Cash", "Thank you for shopping", "Total 9.99"])
    train = {"doc1": page_fingerprint(page), "doc2": page_fingerprint(other)}
    found = overlapping_pages(train, {"eval7": page_fingerprint(noisy)})
    assert [(a, b) for a, b, _ in found] == [("doc1", "eval7")]
