import json
import random

from jsonschema import Draft202012Validator

from train.evaluation.scoring import schema_from_prompt
from train.examples.visual_attributes import visual_attributes
from train.processors import DatasetProcessor


def _record(**extra):
    base = {"id": "d:1", "document_type": "report", "images": ["p.png"], "text": ["x"],
            "fields": [{"section": "header", "name": "company", "data_type": "string", "status": "extracted",
                        "raw_value": "Acme", "normalized_value": ""}],
            "visual_elements": [{"type": "signature", "state": "signed", "description": "at the bottom"},
                                {"type": "checkbox", "state": "checked", "description": "Paid by card"},
                                {"type": "checkbox", "state": "unchecked", "description": "Paid in cash"}],
            "figures": [{"figure_type": "bar_chart", "title": "Sales", "summary": "Sales rise.",
                         "series": [{"name": "sales", "points": [{"label": "2023", "value": 2.0},
                                                                 {"label": "2024", "value": 5.0}]}]}]}
    return dict(base, **extra)


def _found(record):
    return {(a["section"], a["name"]): a["normalized_value"] for a in visual_attributes(record)}


def test_attributes_come_from_the_visual_labels():
    got = _found(_record())
    assert got[("visual_findings", "is_signed")] == "true" and got[("visual_findings", "has_stamp")] == "false"
    assert got[("visual_findings", "paid_by_card_checked")] == "true"
    assert got[("visual_findings", "paid_in_cash_checked")] == "false"
    assert got[("visual_findings", "checked_box_count")] == "1"
    assert got[("figure_1_insights", "trend")] == "increasing"
    assert got[("figure_1_insights", "highest_category")] == "2024"
    assert got[("figure_1_insights", "lowest_value")] == "2"
    assert got[("figure_1_insights", "key_insight")] == "Sales rise."


def test_nothing_is_claimed_that_the_labels_cannot_vouch_for():
    assert visual_attributes(_record(visual_elements=[], figures=[])) == []           # annotated from text only
    got = _found(_record(visual_elements=[{"type": "signature", "state": "unknown"}], figures=[]))
    assert ("visual_findings", "is_signed") not in got
    estimated = _record()
    estimated["figures"][0]["series"][0]["points"][0]["estimated"] = True
    assert ("figure_1_insights", "trend") not in _found(estimated)


def test_schema_extraction_asks_for_them_and_the_answer_validates():
    processor = DatasetProcessor(tasks=["extract_to_schema"])
    visual_only = 0
    for seed in range(40):
        example = processor.sample(_record(), seed=seed)
        schema = schema_from_prompt(example["messages"][0]["content"][-1]["text"])
        answer = json.loads(example["messages"][-1]["content"])
        assert list(Draft202012Validator(schema).iter_errors(answer)) == []
        assert answer["visual_findings"]["is_signed"] is True and "figure_1_insights" in answer
        visual_only += "header" not in answer
    assert 3 < visual_only < 25
    plain = DatasetProcessor(tasks=["extract_to_schema"], visual_attributes=False).sample(_record())
    assert "visual_findings" not in plain["messages"][-1]["content"]


def test_a_chart_without_text_fields_still_gets_schema_extraction():
    example = DatasetProcessor(tasks=["extract_to_schema"]).sample(_record(fields=[]))
    assert "figure_1_insights" in json.loads(example["messages"][-1]["content"])


def _annotated(i, signed):
    return _record(id=f"d:{i}", figures=[], visual_elements=(
        [{"type": "signature", "state": "signed"}] if signed else [{"type": "logo", "state": "present"}]))


def test_training_asks_about_as_many_absent_as_present(tmp_path):
    from train.examples.dataset import DocumentDataset

    rows = [_annotated(i, signed=i % 10 == 0) for i in range(100)]
    for split in ("train", "val"):
        (tmp_path / f"{split}.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    shares = {}
    for split in ("train", "val"):
        data = DocumentDataset(tmp_path, split, DatasetProcessor(tasks=["extract_to_schema"]), load_images=False,
                               samples_per_document=20)
        asked = [json.loads(data[i]["label"]).get("visual_findings", {}).get("is_signed") for i in range(len(data))]
        yes, no = asked.count(True), asked.count(False)
        shares[split] = yes / (yes + no)
    assert 0.4 < shares["train"] < 0.6 and 0.07 < shares["val"] < 0.13


def test_rebalance_moves_whole_small_types_until_val_can_measure():
    from labeller.rebalance import rebalance

    def doc(i, family, figures=False, language="en"):
        return {"id": f"x:{i}", "family_id": family, "language": language, "figures": [{}] if figures else []}

    train = [doc(i, "chart_a", figures=True) for i in range(4)] + [doc(i + 10, "chart_b", figures=True) for i in range(4)]
    train += [doc(i + 20, "big", figures=True) for i in range(40)] + [doc(70, "german", True, "de"), doc(71, "memo")]
    val = [doc(100, "form")]
    new_train, new_val, moved = rebalance(train, val, {"de"}, targets={"figures": 6, "signature": 0, "stamp": 0})
    assert sorted(moved) == ["chart_a", "chart_b"]                      # whole types; never the big or excluded ones
    assert len(new_val) == 9 and len(new_train) == len(train) - 8
    assert not {r["family_id"] for r in new_train} & {r["family_id"] for r in new_val}
    assert rebalance(new_train, new_val, {"de"}, targets={"figures": 6, "signature": 0, "stamp": 0})[2] == []
