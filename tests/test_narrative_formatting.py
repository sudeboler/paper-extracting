"""Conservative cell-start presentation, separate from the read-only audit."""
import pandas as pd
import pytest

from cohort_narrative_policy import (
    audit_narrative_capitalization,
    format_narrative_cell_start,
    format_narrative_frames,
)


@pytest.mark.parametrize("original,expected", [
    ("an observational cohort study", "An observational cohort study"),
    ("  adults with T2DM\n", "  Adults with T2DM\n"),
    ("patients were enrolled. blood was collected.", "Patients were enrolled. blood was collected."),
    ("cross-sectional study", "Cross-sectional study"),
    ("all individuals aged 40 years", "All individuals aged 40 years"),
    ("eGFR was calculated", "eGFR was calculated"),
    ("pH was measured", "pH was measured"),
    ("iPSC-derived cells", "iPSC-derived cells"),
    ("rs123 was investigated", "rs123 was investigated"),
    ("dna repair was assessed", "dna repair was assessed"),
    ("mrna expression was measured", "mrna expression was measured"),
    ("p53 expression was assessed", "p53 expression was assessed"),
    ("Prof. Dr. S. de Jong contributed.", "Prof. Dr. S. de Jong contributed."),
    ("The advisory board... will review the proposal.", "The advisory board... will review the proposal."),
    ("https://example.org", "https://example.org"),
    ("patients", "patients"),
    ("", ""),
    (None, None),
    (0, 0),
    (False, False),
])
def test_cell_start_policy(original, expected):
    result = format_narrative_cell_start(original)
    assert result == expected
    assert type(result) is type(expected)
    assert format_narrative_cell_start(result) == result


def test_frame_scope_and_provenance():
    registry = {"tables": {
        "Collections": {"fields": {
            "description": {"column_type": "text"},
            "other inclusion criteria": {"column_type": "ontology"},
            "id": {"column_type": "text"},
        }},
        "Publications": {"fields": {"title": {"column_type": "text"}}},
    }}
    frames = {
        "Collections": pd.DataFrame({
            "description": ["  patients were enrolled", "eGFR was calculated", None],
            "other inclusion criteria": ["the term", "the term", None],
            "id": ["the study", "study 2", "study 3"],
        }, index=[20, 10, 30]),
        "Publications": pd.DataFrame({"title": ["the publication title"]}),
    }
    original = {name: frame.copy(deep=True) for name, frame in frames.items()}
    changes = format_narrative_frames(registry, frames)
    assert changes == [{"severity": "info", "kind": "narrative_capitalization_applied",
                        "sheet": "Collections", "excel_row": 2, "column": "description",
                        "original": "  patients were enrolled", "formatted": "  Patients were enrolled",
                        "policy": "conservative_cell_start"}]
    expected = original["Collections"].copy()
    expected.iat[0, 0] = "  Patients were enrolled"
    pd.testing.assert_frame_equal(frames["Collections"], expected)
    pd.testing.assert_frame_equal(frames["Publications"], original["Publications"])
    assert format_narrative_frames(registry, frames) == []
    assert [f["original"] for f in audit_narrative_capitalization(registry, frames)] == ["eGFR was calculated"]


def test_missing_registry_does_not_change_frames():
    frame = pd.DataFrame({"description": ["patients were enrolled"]})
    original = frame.copy()
    assert format_narrative_frames(None, {"Collections": frame}) == []
    pd.testing.assert_frame_equal(frame, original)


def test_key_field_is_not_modified_even_if_declared_narrative_text():
    registry = {"tables": {"Collections": {"fields": {
        "description": {"column_type": "text", "key": "2"},
    }}}}
    frame = pd.DataFrame({"description": ["patients were enrolled"]})
    assert format_narrative_frames(registry, {"Collections": frame}) == []
    assert frame.iat[0, 0] == "patients were enrolled"


def test_cli_formats_before_export_and_preserves_audit(monkeypatch, tmp_path):
    import json
    import sys
    from pathlib import Path
    from openpyxl import load_workbook
    import main_cohort as main
    from test_emx2_import_contract_gate import registry as base_registry

    registry = base_registry()
    registry["tables"]["Resources"]["fields"]["description"] = {"column_type": "text"}
    registry["tables"]["Collections"]["fields"]["description"] = {"column_type": "text"}
    root = Path(__file__).resolve().parents[1]
    output = tmp_path / "candidate.xlsx"
    monkeypatch.setattr(sys, "argv", ["main_cohort.py", "-p", "A", "--pdfs", "synthetic.pdf", "-o", str(output)])
    monkeypatch.setenv("COHORT_STRICT_EMX2_IMPORT", "0")
    monkeypatch.setenv("COHORT_DYNAMIC_EMX2_RUNTIME", "1")
    monkeypatch.setenv("COHORT_DYNAMIC_PROMPTS", "0")
    monkeypatch.setenv("MOLGENIS_EMX2_REF", "a" * 40)
    monkeypatch.setenv("PDF_EXTRACT_CONFIG", str(root / "config.cohort.toml"))
    monkeypatch.setenv("PDF_EXTRACT_PROMPTS", str(root / "prompts/prompts_cohort.toml"))
    monkeypatch.setenv("PIPELINE_ISSUES_FILE", str(tmp_path / "issues.json"))
    monkeypatch.setattr(main, "build_runtime_registry", lambda *a, **k: registry)
    monkeypatch.setattr(main, "apply_dynamic_constraints_to_config", lambda *a, **k: {})
    monkeypatch.setattr(main, "OpenAICompatibleClient", lambda **k: object())
    monkeypatch.setattr(main, "load_pdf_text", lambda *a, **k: "Synthetic cohort description")
    monkeypatch.setattr(main, "_collect_pass_result", lambda *a, **k: {
        "name": "Study X", "type": ["Cohort study"], "description": "patients were recruited. eGFR was calculated."})
    monkeypatch.setattr(main, "fix_workbook_dynamic", lambda **k: None)
    main.cli()
    wb = load_workbook(output, read_only=True, data_only=True)
    try:
        header, row = list(wb["Collections"].values)
        assert dict(zip(header, row))["description"] == "Patients were recruited. eGFR was calculated."
    finally:
        wb.close()
    findings = json.loads((tmp_path / "issues.json").read_text())
    assert any(f["kind"] == "narrative_capitalization_applied" and f["sheet"] == "Collections" for f in findings)
    audit = json.loads(Path(str(output) + ".narrative_audit.json").read_text())
    assert audit["finding_count"] == 1
    assert audit["findings"][0]["reason"] == "possible_sentence_start"
