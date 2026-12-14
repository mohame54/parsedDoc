"""The closed section list of `extract` and `propose_schema`."""
import json
import random

import pytest

from train.examples.derive import PROMPTS, derive
from train.examples.render import SCHEMA_RULES
from train.examples.sections import (CANONICAL_SECTIONS, CATCH_ALL, SECTION_LIST_RULE, VISUAL_SECTIONS_RULE,
                                     canonical_fields, canonical_section)
from tests.test_derive import _record


@pytest.mark.parametrize("name, expected", [
    ("personal_information", "personal_information"), ("personal_details", "personal_information"),
    ("applicant_info", "personal_information"), ("persoenliche_angaben", "personal_information"),
    ("donnees_personnelles", "personal_information"), ("dati_anagrafici", "personal_information"),
    ("header", "document_metadata"), ("header_information", "document_metadata"), ("document_info", "document_metadata"),
    ("merchant_information", "organization_information"), ("firma", "organization_information"),
    ("payment_summary", "financial_summary"), ("totals", "financial_summary"), ("zahlungsangaben", "financial_summary"),
    ("transaction_details", "transaction_details"), ("adresse_domicile", "contact_information"),
    ("signature_section", "declarations_and_signatures"), ("dichiarazioni", "declarations_and_signatures"),
    ("remarks", "notes"), ("exercise_1", CATCH_ALL), ("checkboxes", CATCH_ALL), ("", CATCH_ALL)])
def test_a_free_section_name_is_mapped_to_the_closed_list(name, expected):
    assert canonical_section(name) == expected
    assert canonical_section(name) in CANONICAL_SECTIONS


def test_the_list_ends_with_the_catch_all_and_has_no_duplicates():
    assert CANONICAL_SECTIONS[-1] == CATCH_ALL and len(set(CANONICAL_SECTIONS)) == len(CANONICAL_SECTIONS)


def test_fields_keep_everything_but_the_section_and_a_collision_is_renamed_not_lost():
    fields = [{"name": "name", "section": "applicant_info", "raw_value": "A"},
              {"name": "name", "section": "personal_details", "raw_value": "B"},   # merges with the first
              {"name": "date", "section": "header", "raw_value": "C"}]
    out = canonical_fields(fields)
    assert [(f["section"], f["name"]) for f in out] == [("personal_information", "name"),
                                                        ("personal_information", "name_2"),
                                                        ("document_metadata", "date")]
    assert [f["raw_value"] for f in out] == ["A", "B", "C"] and fields[0]["section"] == "applicant_info"   # not mutated


def _sections_of(record, task):
    return next(json.loads(e["messages"][-1]["content"]) for e in derive(record, random.Random(0), [task]))


def test_extract_and_propose_schema_use_only_the_closed_list_for_the_printed_fields():
    record = _record()                                   # the sections `s` and `parties`
    extract = _sections_of(record, "extract")
    assert set(extract["fields"]) <= set(CANONICAL_SECTIONS)
    schema = _sections_of(record, "propose_schema")
    printed = {s for s in schema["properties"] if s != "visual_findings" and not s.endswith("_insights")}
    assert printed and printed <= set(CANONICAL_SECTIONS)


def test_the_prompts_state_the_list_and_how_fields_are_named():
    assert SECTION_LIST_RULE in PROMPTS["extract"][0] and "printed on the page" in PROMPTS["extract"][0]
    rule = SCHEMA_RULES["json_schema"]
    assert SECTION_LIST_RULE in rule and VISUAL_SECTIONS_RULE in rule
    for section in CANONICAL_SECTIONS:
        assert section in PROMPTS["extract"][0] and section in rule


def test_tasks_whose_schema_is_in_the_prompt_keep_the_labels_own_sections():
    out = _sections_of(_record(), "extract_to_schema")          # the schema in the prompt names them: nothing to guess
    assert {"s", "parties"} <= set(out) and not set(out) & set(CANONICAL_SECTIONS)
