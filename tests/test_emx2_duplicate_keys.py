from openpyxl import Workbook

from main_cohort import _find_duplicate_emx2_keys


def _registry():
    return {"tables": {
        "Publications": {"fields": {"resource": {"key": "1"}, "doi": {"key": "1"}}},
        "Organisations": {"fields": {"resource": {"key": "1"}, "id": {"key": "1"}}},
        "Collection events": {"fields": {"resource": {"key": "1"}, "name": {"key": "1"}}},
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
    assert all(f["kind"] == "duplicate_emx2_key" for f in findings)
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
