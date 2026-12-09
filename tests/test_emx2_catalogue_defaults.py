"""Offline regression tests for registry-owned catalogue defaults."""
from copy import deepcopy

import pytest

from cohort_dynamic_prompts import postprocess_section_results_dynamic
from cohort_runtime_utils import _postprocess_section_results


def _field(kind, default, allowed):
    return {"column_type": kind, "default_value": default, "allowed_values": allowed}


def _registry():
    fields = {
        "theme": _field("ontology_array", "= [{name: 'Health'}]", ["Health", "Environment"]),
        "applicable legislation": _field(
            "ontology_array", "= [{name: 'Data Governance Act'}]",
            ["Data Governance Act", "Other supported law"],
        ),
        "access rights": _field(
            "ontology", "= {name: 'Non public'}",
            ["Open access", "Restricted access", "Non public"],
        ),
    }
    return {"tables": {table: {"fields": deepcopy(fields)} for table in (
        "Collections", "Subpopulations", "Collection events"
    )}}


def _results():
    return {
        "task_overview": {"name": "Synthetic cohort", "type": ["Cohort study"]},
        "task_information": {"theme": ["Environment"], "applicable_legislation": ["Other supported law"]},
        "task_access_conditions": {"access_rights": None},
        "task_subpopulations": {"subpopulations": [{"name": "Group A", "theme": ["Environment"]}]},
        "task_collection_events": {"collection_events": [{"name": "Wave 1", "access_rights": "Restricted access"}]},
    }


def _apply(results, registry, text=""):
    _postprocess_section_results(results, text, apply_legacy_catalogue_defaults=False)
    return postprocess_section_results_dynamic(results, text, registry)


def test_dynamic_defaults_augment_without_overwriting_source_values():
    results = _results()
    findings = _apply(results, _registry())
    info = results["task_information"]
    assert info["theme"] == ["Environment", "Health"]
    assert info["applicable_legislation"] == ["Other supported law", "Data Governance Act"]
    assert results["task_access_conditions"]["access_rights"] == "Non public"
    subgroup = results["task_subpopulations"]["subpopulations"][0]
    event = results["task_collection_events"]["collection_events"][0]
    assert subgroup["theme"] == ["Environment", "Health"]
    assert subgroup["applicable_legislation"] == ["Data Governance Act"]
    assert subgroup["access_rights"] == "Non public"
    assert event["theme"] == ["Health"]
    assert event["applicable_legislation"] == ["Data Governance Act"]
    assert event["access_rights"] == "Restricted access"
    assert len(findings) == 8
    assert all(f["kind"] == "schema_default_applied" for f in findings)
    assert any(f["record_name"] == "Wave 1" and f["column"] == "theme" for f in findings)
    before = deepcopy(results)
    assert _apply(results, _registry()) == []
    assert results == before


def test_existing_defaults_are_not_reported_as_new_additions():
    results = _results()
    results["task_information"]["theme"] = ["Health", "Environment"]
    results["task_information"]["applicable_legislation"] = ["Data Governance Act"]
    findings = _apply(results, _registry())
    assert not any(f["table"] == "Collections" and f["column"] in {"theme", "applicable legislation"} for f in findings)
    assert results["task_information"]["theme"] == ["Health", "Environment"]


def test_changed_registry_does_not_inject_legacy_dga():
    results = _results()
    registry = _registry()
    for table in registry["tables"].values():
        table["fields"]["applicable legislation"]["default_value"] = "= [{name: 'Other supported law'}]"
    _apply(results, registry)
    assert results["task_information"]["applicable_legislation"] == ["Other supported law"]
    assert results["task_subpopulations"]["subpopulations"][0]["applicable_legislation"] == ["Other supported law"]
    assert results["task_collection_events"]["collection_events"][0]["applicable_legislation"] == ["Other supported law"]


def test_missing_or_unverified_defaults_do_not_add_unallowed_values():
    results = _results()
    registry = _registry()
    fields = registry["tables"]["Collections"]["fields"]
    fields["theme"]["allowed_values"] = ["Environment"]
    fields["applicable legislation"]["default_value"] = ""
    findings = _apply(results, registry)
    assert results["task_information"]["theme"] == ["Environment"]
    assert results["task_information"]["applicable_legislation"] == ["Other supported law"]
    assert any(f["kind"] == "unverified_schema_default" and f["column"] == "theme" for f in findings)


def test_non_health_context_is_not_forced_to_health():
    results = _results()
    results["task_overview"]["type"] = ["Catalogue"]
    before = deepcopy(results)
    assert _apply(results, _registry()) == []
    assert results == before


@pytest.mark.parametrize("access_rights", ["Open access", "Restricted access", "Non public"])
def test_populated_access_rights_are_preserved(access_rights):
    results = _results()
    results["task_access_conditions"]["access_rights"] = access_rights
    findings = _apply(results, _registry())
    assert results["task_access_conditions"]["access_rights"] == access_rights
    assert not any(f["table"] == "Collections" and f["column"] == "access rights" for f in findings)


def test_request_evidence_precedes_access_default():
    results = _results()
    findings = _apply(results, _registry(), "The data are available upon reasonable request.")
    assert results["task_access_conditions"]["access_rights"] == "Restricted access"
    assert not any(f["table"] == "Collections" and f["column"] == "access rights" for f in findings)


def test_legacy_defaults_remain_unchanged():
    results = _results()
    results["task_information"]["theme"] = []
    _postprocess_section_results(results, "")
    assert results["task_information"]["theme"] == ["Health"]
    assert results["task_information"]["applicable_legislation"] == ["Other supported law", "Data Governance Act"]
    assert results["task_collection_events"]["collection_events"][0]["applicable_legislation"] == ["Data Governance Act"]
    assert results["task_access_conditions"]["access_rights"] is None
