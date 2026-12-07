"""Schema attributes that are answered by LOOKING at the page, not by copying printed text: is it signed, is a box
ticked, which way does a chart go. They are built from the labelled visual elements and figures, in the shape of a
record's fields, so schema extraction asks for them next to the text fields.

Only what the labels can vouch for:
  * "no signature / stamp / logo" is said only for documents that got the visual annotation (they have a layout or
    visual elements). A text-only annotation has empty lists whatever the page shows.
  * a chart's highest, lowest and trend only when every value was read exactly.
  * no colours: the fax scenario of the degradation removes them.
"""
from __future__ import annotations

import re

from labeller.validate import trend_of

SECTION = "visual_findings"
_CHARTS = ("bar_chart", "line_chart", "area_chart", "scatter_plot", "pie_chart")
_STATE_WORDS = ("check", "tick", "empty", "filled", "select", "marked", "blank", "cross")
_MAX_CHECKBOXES, _MAX_FIGURES = 6, 3


def _attribute(section: str, name: str, data_type: str, value, description: str) -> dict:
    text = ("true" if value else "false") if isinstance(value, bool) else str(value)
    return {"section": section, "name": name, "data_type": data_type, "status": "extracted",
            "raw_value": text, "normalized_value": text, "description": description}


def _number(value: float):
    return int(value) if float(value).is_integer() else value


def _elements(record: dict) -> list[dict]:
    elements = record.get("visual_elements") or []
    if not elements and not record.get("layout"):
        return []                                             # not looked at: say nothing
    out = []
    signatures = [e for e in elements if e.get("type") == "signature"]
    signed = any(e.get("state") in ("signed", "present") for e in signatures)
    if signed or not signatures:                              # an unclear signature line is left out
        out.append(_attribute(SECTION, "is_signed", "boolean", signed,
                              "Whether the document carries a signature, judged from the page image."))
    for kind in ("stamp", "logo"):
        out.append(_attribute(SECTION, f"has_{kind}", "boolean", any(e.get("type") == kind for e in elements),
                              f"Whether a {kind} is visible anywhere on the pages."))
    boxes = [e for e in elements if e.get("type") == "checkbox"]
    if boxes and all(e.get("state") in ("checked", "unchecked") for e in boxes):
        out.append(_attribute(SECTION, "checked_box_count", "number", sum(e["state"] == "checked" for e in boxes),
                              "How many checkboxes are ticked."))
    named: dict[str, list[dict]] = {}
    for e in boxes:
        text = " ".join(str(e.get("description", "")).split())
        slug = "_".join(re.findall(r"[a-z0-9]+", text.lower()))[:48].strip("_")
        if slug and not any(w in text.lower() for w in _STATE_WORDS):
            named.setdefault(slug, []).append(e)
    for slug, same in list(named.items())[:_MAX_CHECKBOXES]:
        if len(same) == 1 and same[0].get("state") in ("checked", "unchecked"):
            out.append(_attribute(SECTION, f"{slug}_checked", "boolean", same[0]["state"] == "checked",
                                  f"Whether the checkbox for '{same[0]['description']}' is ticked."))
    return out


def _figure(number: int, figure: dict) -> list[dict]:
    section = f"figure_{number}_insights"
    title = " ".join(str(figure.get("title") or "").split())
    where = f"the figure '{title}'" if title else f"figure {number}"
    out = [_attribute(section, "figure_type", "string", figure.get("figure_type") or "other",
                      f"The kind of {where}: bar_chart, line_chart, pie_chart, diagram, photo and so on.")]
    if title:
        out.append(_attribute(section, "title", "string", title, f"The title of figure {number}."))
    summary = " ".join(str(figure.get("summary") or "").split())
    if summary:
        out.append(_attribute(section, "key_insight", "string", summary, f"What {where} shows, in a sentence."))
    if figure.get("figure_type") not in _CHARTS:
        return out
    series = next((s for s in figure.get("series") or [] if len(s.get("points") or []) >= 2), None)
    if series is None or any(p.get("estimated") for p in series["points"]):
        return out
    points = series["points"]
    values = [float(p["value"]) for p in points]
    of = f"{series.get('name') or 'the values'} in {where}"
    if trend_of(figure) != "not_applicable":
        out.append(_attribute(section, "trend", "string", trend_of(figure),
                              f"Direction of {of}: increasing, decreasing, stable or mixed."))
    for name, pick in (("highest", max), ("lowest", min)):
        best = pick(values)
        if values.count(best) == 1:
            out.append(_attribute(section, f"{name}_category", "string", points[values.index(best)]["label"],
                                  f"The category with the {name} value of {of}."))
            out.append(_attribute(section, f"{name}_value", "number", _number(best), f"The {name} value of {of}."))
    return out


BALANCED = ("is_signed", "has_stamp", "has_logo")


def absent_keep_rates(records: list[dict]) -> dict[str, float]:
    """For each yes/no about a signature, stamp or logo: the share of the "no" answers to ask, so that the training
    set has about as many "no" as "yes". Without this "false" is right nine times in ten without looking."""
    counts = {name: [0, 0] for name in BALANCED}                     # [yes, no]
    for record in records:
        for attribute in _elements(record):
            if attribute["name"] in counts:
                counts[attribute["name"]][attribute["raw_value"] == "false"] += 1
    return {name: min(1.0, yes / no) for name, (yes, no) in counts.items() if yes and no}


def drop_surplus_absent(attributes: list[dict], keep: dict[str, float], rng) -> list[dict]:
    return [a for a in attributes
            if not (a["raw_value"] == "false" and a["name"] in keep and rng.random() >= keep[a["name"]])]


def visual_attributes(record: dict) -> list[dict]:
    out = _elements(record)
    for number, figure in enumerate((record.get("figures") or [])[:_MAX_FIGURES], start=1):
        out += _figure(number, figure)
    return out
