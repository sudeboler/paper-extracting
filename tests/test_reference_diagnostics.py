"""Preserve existing matching decisions while documenting omitted references."""
import json
import sys
from pathlib import Path

import pytest
from openpyxl import load_workbook

import main_cohort as main
from test_emx2_composite_references import _registry, COLUMNS
from test_emx2_import_contract_gate import registry as strict_registry


def expand(collection, contacts=(), organisations=()):
    findings = []
    kwargs = dict(collection_columns=COLUMNS, contact_rows=list(contacts),
                  organisation_rows=list(organisations), registry=_registry())
    result = main._expand_collection_composite_refs([collection], **kwargs, issues=findings)
    # Diagnostic collection must never affect output or mutate input.
    assert result == main._expand_collection_composite_refs([collection], **kwargs)
    return result[0][0], findings


def test_empty_references_not_reported():
    row, findings = expand({"id": "Study X", "publisher": None, "creator": "[]", "contact point": ""})
    assert findings == []
    assert row["publisher.id"] == row["creator.id"] == row["contact point.first name"] == ""


def test_valid_references_not_reported():
    row, findings = expand({"id": "Study X", "publisher": "A", "creator": ["A", "B"], "contact point": "Jane Doe"},
                           contacts=[{"resource": "Study X", "first name": "Jane", "last name": "Doe"}],
                           organisations=[{"resource": "Study X", "id": x} for x in ("A", "B")])
    assert findings == []
    assert row["creator.resource"] == "Study X,Study X"
    assert row["creator.id"] == "A,B"
    assert row["contact point.first name"] == "Jane"


@pytest.mark.parametrize("field,target", [("publisher", "Organisations"), ("creator", "Organisations"), ("contact point", "Contacts")])
def test_unresolved_tokens_reported(field, target):
    row, findings = expand({"id": "Study X", field: "Missing"})
    assert len(findings) == 1
    f = findings[0]
    assert (f["severity"], f["kind"], f["resource"], f["column"], f["target_table"], f["original_reference"], f["reason"]) == (
        "warning", "unresolved_collection_composite_reference", "Study X", field, target, "Missing", "no_complete_same_resource_match")
    assert f["candidate_keys"] == []
    assert row[f"{field}.resource"] == ""


def test_ambiguous_candidates_preserved_in_report():
    row, findings = expand({"id": "Study X", "publisher": "Shared label"}, organisations=[
        {"resource": "Study X", "id": "B", "name": "Shared label"},
        {"resource": "Study X", "id": "A", "name": "Shared label"},
        {"resource": "Other study", "id": "C", "name": "Shared label"},
    ])
    assert row["publisher.id"] == ""
    assert findings[0]["reason"] == "ambiguous"
    assert findings[0]["candidate_keys"] == [{"resource": "Study X", "id": "A"}, {"resource": "Study X", "id": "B"}]


def test_cross_resource_reference_remains_unresolved():
    row, findings = expand({"id": "Study X", "publisher": "A"}, organisations=[{"resource": "Other study", "id": "A"}])
    assert row["publisher.id"] == ""
    assert findings[0]["reason"] == "no_complete_same_resource_match"


def test_incomplete_target_not_invented():
    row, findings = expand({"id": "Study X", "publisher": "A"}, organisations=[{"resource": "Study X", "name": "A"}])
    assert row["publisher.id"] == ""
    assert findings[0]["original_reference"] == "A"


def test_partial_creator_array_retains_valid_matches_and_reports_missing():
    collection = {"id": "Study X", "creator": 'A,Missing,"Lab, B"'}
    row, findings = expand(collection, organisations=[{"resource": "Study X", "id": x} for x in ("A", "Lab, B")])
    assert row["creator.resource"] == "Study X,Study X"
    assert row["creator.id"] == 'A,"Lab, B"'
    assert [f["original_reference"] for f in findings] == ["Missing"]
    assert collection["creator"] == 'A,Missing,"Lab, B"'


def test_cli_persists_reference_omissions(monkeypatch, tmp_path):
    root = Path(__file__).resolve().parents[1]
    output = tmp_path / "candidate.xlsx"
    reg = strict_registry()
    reg["tables"]["Contacts"]["fields"]["organisation"] = {"column_type": "ref", "ref_table": "Organisations"}
    monkeypatch.setattr(sys, "argv", ["main_cohort.py", "-p", "A", "F1", "F2", "--pdfs", "synthetic.pdf", "-o", str(output)])
    monkeypatch.setenv("COHORT_STRICT_EMX2_IMPORT", "1")
    monkeypatch.setenv("COHORT_DYNAMIC_EMX2_RUNTIME", "1")
    monkeypatch.setenv("COHORT_DYNAMIC_PROMPTS", "0")
    monkeypatch.setenv("MOLGENIS_EMX2_REF", "a" * 40)
    monkeypatch.setenv("PDF_EXTRACT_CONFIG", str(root / "config.cohort.toml"))
    monkeypatch.setenv("PDF_EXTRACT_PROMPTS", str(root / "prompts/prompts_cohort.toml"))
    monkeypatch.setenv("PIPELINE_ISSUES_FILE", str(tmp_path / "issues.json"))
    monkeypatch.setattr(main, "build_runtime_registry", lambda *a, **k: reg)
    monkeypatch.setattr(main, "apply_dynamic_constraints_to_config", lambda *a, **k: {})
    monkeypatch.setattr(main, "OpenAICompatibleClient", lambda **k: object())
    monkeypatch.setattr(main, "load_pdf_text", lambda *a, **k: "Synthetic cohort description")
    responses = {
        "task_overview": {"name": "Study X", "type": ["Cohort study"]},
        "task_contributors_org": {"organisations_involved": [{"id": "A", "type": "Organisation", "organisation": "Example University"}], "publisher": "Missing", "creator": ["A", "Missing"]},
        "task_contributors_people": {"people_involved": [{"first_name": "Jane", "last_name": "Doe", "organisation": "Unrepresented institution"}], "contact_point_first_name": "Jane", "contact_point_last_name": "Doe"},
    }
    monkeypatch.setattr(main, "_collect_pass_result", lambda *a, **k: responses[k["section_key"]])
    monkeypatch.setattr(main, "fix_workbook_dynamic", lambda **k: None)
    main.cli()
    findings = json.loads((tmp_path / "issues.json").read_text())
    composite = [f for f in findings if f["kind"] == "unresolved_collection_composite_reference"]
    assert {(f["column"], f["original_reference"]) for f in composite} == {("publisher", "Missing"), ("creator", "Missing")}
    contacts = [f for f in findings if f["kind"] == "unresolved_contact_organisation_reference"]
    assert len(contacts) == 1 and contacts[0]["original_reference"] == "Unrepresented institution"
    with openpyxl_read(output) as wb:
        h, r = list(wb["Collections"].values)
        row = dict(zip(h, r))
        assert row["publisher.id"] is None
        assert row["creator.id"] == "A"
        assert row["contact point.first name"] == "Jane"


from contextlib import contextmanager


@contextmanager
def openpyxl_read(path):
    wb = load_workbook(path, read_only=True, data_only=True)
    try:
        yield wb
    finally:
        wb.close()
