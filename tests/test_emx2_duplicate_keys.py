from openpyxl import Workbook
from zipfile import BadZipFile
import pytest

from main_cohort import _find_duplicate_emx2_keys, _reconcile_compatible_emx2_rows


def _registry():
    return {"tables": {
        "Publications": {"fields": {"resource": {"key": "1"}, "doi": {"key": "1"}}},
        "Organisations": {"fields": {"resource": {"key": "1"}, "id": {"key": "1"}}},
        "Collection events": {"fields": {"resource": {"key": "1"}, "name": {"key": "1"}}},
        "Subpopulations": {"fields": {"resource": {"key": "1"}, "name": {"key": "1"}, "pid": {"key": "2"}}},
    }}


def test_duplicate_primary_keys_are_reported_without_changing_workbook(tmp_path):
    path = tmp_path / "model_output.xlsx"
    wb = Workbook()
    pub = wb.active
    pub.title = "Publications"
    pub.append(["resource", "doi", "title"])
    pub.append(["Study X", "10.1234/abc", "Paper"])
    pub.append(["Study X", "10.1234/abc", "Results table caption"])

    org = wb.create_sheet("Organisations")
    org.append(["resource", "id", "name"])
    org.append(["Study X", "ORG1", "Lab"])
    org.append(["Study X", "ORG1", "Research lab"])

    events = wb.create_sheet("Collection events")
    events.append(["resource", "name", "description"])
    events.append(["Study X", "T1", "Baseline"])
    events.append(["Study X", "T1", "Initial visit"])
    events.append(["Study X", "T2", "Follow-up"])
    events.append(["Study X", "T2", "Second visit"])
    wb.save(path)

    before = path.read_bytes()
    findings = _find_duplicate_emx2_keys(str(path), _registry())
    assert len(findings) == 4
    assert [(f["table"], f["rows"]) for f in findings] == [
        ("Publications", [2, 3]),
        ("Organisations", [2, 3]),
        ("Collection events", [2, 3]),
        ("Collection events", [4, 5]),
    ]
    assert all(f["kind"] == "duplicate_emx2_key" and f["severity"] == "error" for f in findings)
    assert path.read_bytes() == before


def test_distinct_primary_keys_do_not_trigger_warnings(tmp_path):
    path = tmp_path / "valid_output.xlsx"
    wb = Workbook()
    ws = wb.active
    ws.title = "Publications"
    ws.append(["resource", "doi"])
    ws.append(["Study X", "10.1234/abc"])
    ws.append(["Study Y", "10.1234/abc"])
    ws.append(["Study X", "10.1234/def"])
    wb.save(path)

    assert _find_duplicate_emx2_keys(str(path), _registry()) == []


def test_audit_uses_schema_keys_on_other_tables(tmp_path):
    path = tmp_path / "more_tables.xlsx"
    wb = Workbook()
    sheet = wb.active
    sheet.title = "Subpopulations"
    sheet.append(["resource", "name", "pid"])
    sheet.append(["Study X", "Group A", "pid-1"])
    sheet.append(["Study X", "Group A", "pid-2"])
    wb.save(path)
    findings = _find_duplicate_emx2_keys(str(path), _registry())
    assert len(findings) == 1
    assert findings[0]["key"] == {"resource": "Study X", "name": "Group A"}


def test_reconcile_identical_and_complementary_rows_without_loss():
    rows = [
        {"resource": "Study X", "id": "ORG1", "name": "Lab", "email": "", "role": "Data holder"},
        {"resource": "Study X", "id": "ORG1", "name": "Lab", "email": "lab@example.org", "role": "Data holder"},
        {"resource": "Study Y", "id": "ORG1", "name": "Other Lab", "email": "", "role": ""},
    ]
    result, merge_issues = _reconcile_compatible_emx2_rows(rows, table_name="Organisations", registry=_registry())
    assert len(result) == 2
    assert result[0]["email"] == "lab@example.org"
    assert result[0]["role"] == "Data holder"
    assert result[1] == rows[2]
    assert len(merge_issues) == 1
    assert merge_issues[0]["kind"] == "compatible_emx2_key_merge"
    assert rows[0]["email"] == ""  # never mutate the original extraction records


def test_conflicting_rows_preserved_for_gate():
    rows = [
        {"resource": "Study X", "name": "T1", "access rights": "Non public"},
        {"resource": "Study X", "name": "T1", "access rights": "Restricted access"},
    ]
    result, merge_issues = _reconcile_compatible_emx2_rows(rows, table_name="Collection events", registry=_registry())
    assert result == rows
    assert merge_issues == []


def test_missing_primary_key_and_false_zero_are_not_invented_or_ignored():
    rows = [
        {"resource": "Study X", "doi": "", "title": "No DOI"},
        {"resource": "Study X", "doi": "", "title": "Another no DOI"},
        {"resource": "Study X", "doi": "10.1234/abc", "title": "Paper", "count": 0, "flag": False},
        {"resource": "Study X", "doi": "10.1234/abc", "title": "Paper", "count": 0, "flag": False},
    ]
    result, merge_issues = _reconcile_compatible_emx2_rows(rows, table_name="Publications", registry=_registry())
    assert len(result) == 3
    assert result[2]["count"] == 0 and result[2]["flag"] is False
    assert len(merge_issues) == 1


def test_reconcile_does_not_union_or_replace_conflicting_arrays():
    rows = [
        {"resource": "Study X", "name": "T1", "core variables": "BMI,glucose"},
        {"resource": "Study X", "name": "T1", "core variables": "BMI,glucose,HDL"},
    ]
    result, merge_issues = _reconcile_compatible_emx2_rows(rows, table_name="Collection events", registry=_registry())
    assert result == rows
    assert merge_issues == []


def test_reconcile_uses_valid_zero_key_without_mutating_identity():
    rows = [
        {"resource": "Study X", "id": 0, "name": "Lab"},
        {"resource": "Study X", "id": 0, "name": "Lab", "email": "contact@example.org"},
    ]
    result, merge_issues = _reconcile_compatible_emx2_rows(rows, table_name="Organisations", registry=_registry())
    assert len(result) == 1
    assert result[0]["email"] == "contact@example.org"
    assert len(merge_issues) == 1


def test_corrupt_workbook_cannot_pass_primary_key_audit(tmp_path):
    path = tmp_path / "corrupt.xlsx"
    path.write_bytes(b"not an xlsx archive")
    with pytest.raises(BadZipFile):
        _find_duplicate_emx2_keys(str(path), _registry())
