"""CPU-only checks for the opt-in strict staging contract."""
import sys

import pytest
from openpyxl import Workbook

import main_cohort as main


def registry():
    conditional = "if(hricore === true) 'This field is mandatory for HRICore compatibility'"
    child_conditional = "if(resource?.hricore === true) 'This field is mandatory for HRICore compatibility'"
    resource_fields = {"id": {"key": "1", "required": "TRUE"}, "pid": {"key": "2"},
                       "name": {"key": "3", "required": "TRUE"}, "hricore": {"column_type": "bool"}}
    return {"tables": {
        "Resources": {"fields": resource_fields},
        "Collections": {"extends": "Resources", "fields": {**resource_fields,
            "publisher": {"column_type": "ref", "ref_table": "Organisations", "required": conditional},
            "creator": {"column_type": "ref_array", "ref_table": "Organisations"},
            "contact point": {"column_type": "ref", "ref_table": "Contacts"}}},
        "Organisations": {"fields": {"resource": {"key": "1", "column_type": "ref", "ref_table": "Resources"},
                                     "id": {"key": "1"}, "email": {"required": child_conditional},
                                     "organisation": {"column_type": "ref", "ref_schema": "CatalogueOntologies", "ref_table": "Organisations"}}},
        "Contacts": {"fields": {"resource": {"key": "1", "column_type": "ref", "ref_table": "Resources"},
                                "first name": {"key": "1"}, "last name": {"key": "1"},
                                "statement of consent personal data": {"required": "TRUE"}}},
        "Publications": {"fields": {"resource": {"key": "1", "column_type": "ref", "ref_table": "Resources"},
                                     "doi": {"key": "1"}, "title": {"required": "TRUE"}}},
    }}


HEADERS = ["id", "pid", "name", "hricore", "publisher.resource", "publisher.id", "creator.resource", "creator.id",
           "contact point.resource", "contact point.first name", "contact point.last name"]


def workbook(tmp_path, *, collection=None, publications=None, organisations=None, extra=None):
    wb = Workbook()
    ws = wb.active
    ws.title = "Collections"
    ws.append(HEADERS)
    ws.append(collection if collection is not None else ["Study X", None, "Study X", False])
    org = wb.create_sheet("Organisations")
    org.append(["resource", "id", "email", "organisation"])
    for row in organisations if organisations is not None else [["Study X", "ORG1", None, "External university"]]:
        org.append(row)
    contacts = wb.create_sheet("Contacts")
    contacts.append(["resource", "first name", "last name", "statement of consent personal data"])
    contacts.append(["Study X", "Jane", "Doe", False])
    if publications is not None:
        pub = wb.create_sheet("Publications")
        for row in publications:
            pub.append(row)
    if extra is not None:
        name, rows = extra
        sheet = wb.create_sheet(name)
        for row in rows:
            sheet.append(row)
    path = tmp_path / "candidate.xlsx"
    wb.save(path)
    return path


def check(path):
    original = path.read_bytes()
    findings = main._find_emx2_import_contract_issues(str(path), registry())
    assert path.read_bytes() == original
    assert all(f["severity"] == "error" for f in findings)
    return findings


def kinds(path):
    return {f["kind"] for f in check(path)}


def test_valid_optional_pid_false_consent_external_ref_and_multiple_creators(tmp_path):
    path = workbook(tmp_path, collection=["Study X", None, "Study X", False, "Study X", "ORG1",
                                         "Study X,Study X", 'ORG1,"Lab, B"', "Study X", "Jane", "Doe"],
                    organisations=[["Study X", "ORG1", None, "External university"], ["Study X", "Lab, B"]])
    assert check(path) == []


def test_incomplete_key_detected_without_inventing_value(tmp_path):
    path = workbook(tmp_path, publications=[["resource", "doi", "title"], ["Study X", None, "Paper"]])
    assert "incomplete_emx2_key" in kinds(path)


def test_missing_primary_key_header(tmp_path):
    path = workbook(tmp_path, publications=[["resource", "title"], ["Study X", "Paper"]])
    assert "emx2_key_columns_missing" in kinds(path)


def test_blank_row_is_not_incomplete(tmp_path):
    path = workbook(tmp_path, publications=[["resource", "doi", "title"], [None, None, None]])
    assert check(path) == []


def test_unknown_populated_sheet_is_not_silently_skipped(tmp_path):
    path = workbook(tmp_path, extra=("Unknown", [["name"], ["Data"]]))
    assert "emx2_key_coverage_missing" in kinds(path)


def test_required_title_and_false_consent(tmp_path):
    path = workbook(tmp_path, publications=[["resource", "doi", "title"], ["Study X", "10.1234/abc", None]])
    assert [(f["table"], f["column"]) for f in check(path) if f["kind"] == "missing_emx2_required_value"] == [("Publications", "title")]


def test_hricore_required_fields_resolve_through_parent_inheritance(tmp_path):
    path = workbook(tmp_path, collection=["Study X", None, "Study X", True])
    missing = {(f["table"], f["column"]) for f in check(path) if f["kind"] == "missing_emx2_required_value"}
    assert missing == {("Collections", "publisher"), ("Organisations", "email")}


def test_inherited_key_collision(tmp_path):
    path = workbook(tmp_path, extra=("Resources", [["id", "name"], ["Study X", "Study X"]]))
    assert "duplicate_emx2_inherited_key" in kinds(path)


def test_misaligned_creator_and_incomplete_contact(tmp_path):
    path = workbook(tmp_path, collection=["Study X", None, "Study X", False, None, None,
                                         "Study X,Study X", "ORG1", "Study X", "Jane", None])
    assert {f["column"] for f in check(path) if f["kind"] == "invalid_emx2_composite_reference"} == {"creator", "contact point"}


def test_unresolved_local_target(tmp_path):
    path = workbook(tmp_path, collection=["Study X", None, "Study X", False, "Study X", "Not present"],
                    publications=[["resource", "doi", "title"], ["Other resource", "10.1234/abc", "Paper"]])
    assert {f["column"] for f in check(path) if f["kind"] == "unresolved_emx2_local_reference"} == {"publisher", "resource"}


def test_cross_resource_reference_does_not_pass(tmp_path):
    path = workbook(tmp_path, collection=["Study X", None, "Study X", False, "Study Y", "ORG2"],
                    organisations=[["Study Y", "ORG2"]], extra=("Resources", [["id", "name"], ["Study Y", "Study Y"]]))
    assert "cross_resource_emx2_reference" in kinds(path)


def test_zero_key_is_not_missing(tmp_path):
    path = workbook(tmp_path, organisations=[["Study X", 0]])
    assert check(path) == []


def test_missing_registry_fails(tmp_path):
    with pytest.raises(ValueError, match="Missing EMX2 table definitions"):
        main._find_emx2_import_contract_issues(str(workbook(tmp_path)), {})


def test_strict_mode_requires_dynamic_runtime(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["main_cohort.py"])
    monkeypatch.setenv("COHORT_STRICT_EMX2_IMPORT", "1")
    monkeypatch.setenv("COHORT_DYNAMIC_EMX2_RUNTIME", "0")
    with pytest.raises(SystemExit, match="requires the dynamic runtime"):
        main.cli()


def test_strict_mode_requires_pin(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["main_cohort.py"])
    monkeypatch.setenv("COHORT_STRICT_EMX2_IMPORT", "1")
    monkeypatch.setenv("COHORT_DYNAMIC_EMX2_RUNTIME", "1")
    monkeypatch.setenv("MOLGENIS_EMX2_REF", "main")
    with pytest.raises(SystemExit, match="requires a pinned"):
        main.cli()


def test_strict_registry_failure_does_not_fall_back(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["main_cohort.py"])
    monkeypatch.setenv("COHORT_STRICT_EMX2_IMPORT", "1")
    monkeypatch.setenv("COHORT_DYNAMIC_EMX2_RUNTIME", "1")
    monkeypatch.setenv("COHORT_DYNAMIC_PROMPTS", "1")
    monkeypatch.delenv("PDF_EXTRACT_PROMPTS", raising=False)
    monkeypatch.setenv("MOLGENIS_EMX2_REF", "a" * 40)
    monkeypatch.setattr(main, "_load_toml_file", lambda *a, **k: {})
    def fail(*args, **kwargs):
        raise ValueError("synthetic registry error")
    monkeypatch.setattr(main, "build_runtime_registry", fail)
    with pytest.raises(SystemExit, match="Strict EMX2 runtime initialization failed"):
        main.cli()


def test_missing_composite_headers_are_not_accepted(tmp_path):
    path = workbook(tmp_path)
    from openpyxl import load_workbook
    wb = load_workbook(path)
    wb["Collections"].delete_cols(6)
    wb.save(path)
    wb.close()
    assert "invalid_emx2_composite_headers" in kinds(path)


@pytest.mark.parametrize("strict", [True, False])
def test_normalization_failure_strict_gate_and_legacy_compatibility(monkeypatch, tmp_path, strict):
    """Exercise the actual CLI with synthetic extraction results, no inference."""
    import json
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    output = tmp_path / "candidate.xlsx"
    monkeypatch.setattr(sys, "argv", ["main_cohort.py", "-p", "A", "--pdfs", "synthetic.pdf", "-o", str(output)])
    monkeypatch.setenv("COHORT_STRICT_EMX2_IMPORT", "1" if strict else "0")
    monkeypatch.setenv("COHORT_DYNAMIC_EMX2_RUNTIME", "1")
    monkeypatch.setenv("COHORT_DYNAMIC_PROMPTS", "0")
    monkeypatch.setenv("MOLGENIS_EMX2_REF", "a" * 40)
    monkeypatch.setenv("PDF_EXTRACT_CONFIG", str(root / "config.cohort.toml"))
    monkeypatch.setenv("PDF_EXTRACT_PROMPTS", str(root / "prompts/prompts_cohort.toml"))
    monkeypatch.setenv("PIPELINE_ISSUES_FILE", str(tmp_path / "issues.json"))
    monkeypatch.setattr(main, "build_runtime_registry", lambda *a, **k: registry())
    monkeypatch.setattr(main, "apply_dynamic_constraints_to_config", lambda *a, **k: {})
    monkeypatch.setattr(main, "OpenAICompatibleClient", lambda **k: object())
    monkeypatch.setattr(main, "load_pdf_text", lambda *a, **k: "Synthetic cohort description")
    monkeypatch.setattr(main, "_collect_pass_result", lambda *a, **k: {"name": "Study X", "type": ["Cohort study"]})
    def fail(*a, **k):
        raise ValueError("synthetic normalization error")
    monkeypatch.setattr(main, "fix_workbook_dynamic", fail)
    monkeypatch.setattr(main, "_resolve_schema_xlsx", lambda *a, **k: "synthetic-schema.xlsx")
    monkeypatch.setattr(main, "_resolve_ref_organisations_csv", lambda: None)
    calls = []
    monkeypatch.setattr(main, "fix_workbook", lambda **k: calls.append(k))
    if strict:
        with pytest.raises(SystemExit, match="Strict EMX2 normalization failed"):
            main.cli()
        assert calls == []
        assert any(f["kind"] == "strict_emx2_normalization_failed" for f in json.loads((tmp_path / "issues.json").read_text()))
    else:
        main.cli()
        assert len(calls) == 1
    assert output.is_file()
