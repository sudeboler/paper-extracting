"""Offline regression tests for final extraction scope and evidence preservation."""
import json
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

from cohort_runtime_utils import (
    load_config, _merge_subpopulation_item, _select_subpopulation_detail,
)
from extract_pipeline import (
    BASE_SYSTEM_EXTRACT_MSG, _merge_json_results, build_context_prefix_messages,
    extract_fields,
)
from llm_client import OpenAICompatibleClient


ROOT = Path(__file__).resolve().parents[1]


def test_maintained_prompt_contract_and_scope():
    cfg = load_config(str(ROOT / "config.cohort.toml"),
                      str(ROOT / "prompts/prompts_cohort.toml"))
    tasks = {k: v for k, v in cfg.items() if k.startswith("task_")}
    assert len(tasks) == 14
    for task in tasks.values():
        assert isinstance(json.loads(task["template_json"]), dict)
    event = tasks["task_collection_events"]["instructions"]
    assert "only when the source explicitly links" in event
    assert "not the count of an entire collection event" in event
    assert "Do NOT reuse total cohort size." not in event
    population = tasks["task_population"]["instructions"]
    assert "Do not copy analysis-specific exclusions" in population
    subgroup = tasks["task_subpopulations"]["instructions"]
    assert "subgroup rows AND subgroup columns" in subgroup
    assert "Do NOT infer female/male counts from total" in subgroup
    information = tasks["task_information"]["instructions"]
    assert "Match DOI and title from the same publication" in information
    assert "resource funding distinct from funding for an individual author" in information
    organisations = tasks["task_contributors_org"]["instructions"]
    assert "not the journal/article publisher" in organisations
    assert "Each item must equal an organisations_involved.id" in organisations
    people = tasks["task_contributors_people"]["instructions"]
    assert "an unnamed management-team mailbox is not a named person" in people
    for task in ("task_access_conditions", "task_collection_events", "task_subpopulations"):
        assert "personal data" in tasks[task]["instructions"]
        assert "Non public" in tasks[task]["instructions"]
    # Source evidence/default distinction and original PID contract are retained.
    assert "Always return null for the catalogue collection PID" in tasks["task_overview"]["instructions"]
    assert "extraction must not default" in information


@pytest.mark.parametrize("empty", [None, "", "  ", [], {}, {"nested": None}])
def test_chunk_empty_result_does_not_replace_populated_value(empty):
    assert _merge_json_results({"n": 42}, {"n": empty}) == {"n": 42}


@pytest.mark.parametrize("value", [0, False])
def test_zero_and_false_survive_empty_chunk(value):
    assert _merge_json_results({"value": value}, {"value": None}) == {"value": value}
    assert _merge_json_results({"value": None}, {"value": value}) == {"value": value}


def test_chunk_lists_and_same_values_preserve_established_behavior(caplog):
    out = _merge_json_results({"label": "Study", "terms": ["A", "B"]},
                              {"label": "Study", "terms": ["a", "C"]})
    assert out == {"label": "Study", "terms": ["A", "B", "C"]}
    assert "Chunk merge conflict" not in caplog.text


@pytest.mark.parametrize("before,after", [(10, 20), (0, False), ({"a": 1}, {"a": 2})])
def test_populated_chunk_conflicts_keep_both_values_in_log(before, after, caplog):
    out = _merge_json_results({"field": before}, {"field": after})
    assert out["field"] == after
    record = next(r.message for r in caplog.records if "Chunk merge conflict" in r.message)
    data = json.loads(record.split(": ", 1)[1])
    assert data == {"field": "field", "previous": before, "incoming": after,
                    "policy": "last_populated_value"}


def test_actual_chunked_extraction_reports_conflicting_counts(caplog):
    replies = iter(['{"n": 42}', '{"n": 17}'])
    client = SimpleNamespace(chat=lambda *args, **kwargs: next(replies))
    result = extract_fields(client, "A" * 3000, template_json='{"n":"integer|null"}',
                            chunking_enabled=True, long_text_threshold_chars=100,
                            chunk_size_chars=2000, chunk_overlap_chars=0)
    assert result["n"] == 17
    assert "Chunk merge conflict" in caplog.text


def test_strict_subpopulation_does_not_take_unrelated_row(caplog):
    seed = {"name": "Stable A", "number_of_participants": 42}
    wrong = {"name": "Stable B", "number_of_participants": 17}
    assert _select_subpopulation_detail(seed, [wrong]) == wrong  # legacy behaviour
    chosen = _select_subpopulation_detail(seed, [wrong], strict_identity=True)
    assert chosen is None
    assert _merge_subpopulation_item(seed, chosen) == seed
    assert "no_matching_identity" in caplog.text


def test_strict_subpopulation_matches_exact_label_or_pid():
    seed = {"name": "Group A", "pid": "A1"}
    by_name = {"name": " group a ", "n": 5}
    by_pid = {"name": "Group A revised", "pid": "A1", "n": 7}
    assert _select_subpopulation_detail(seed, [by_name], strict_identity=True) == by_name
    assert _select_subpopulation_detail(seed, [by_pid], strict_identity=True) == by_pid
    assert _select_subpopulation_detail(seed, [dict(by_name, pid="B2")], strict_identity=True) is None


def test_strict_subpopulation_refuses_conflicting_candidates(caplog):
    seed = {"name": "Group A"}
    details = [{"name": "Group A", "n": 1}, {"name": "Group A", "n": 2}]
    assert _select_subpopulation_detail(seed, details, strict_identity=True) is None
    assert "ambiguous_identity" in caplog.text
    assert _select_subpopulation_detail(seed, [details[0], details[0]], strict_identity=True) == details[0]


def test_model_identity_is_not_invented_in_extraction_prompt():
    assert "Qwen" not in BASE_SYSTEM_EXTRACT_MSG
    assert "JSON only" in BASE_SYSTEM_EXTRACT_MSG
    assert build_context_prefix_messages("text")[0]["content"] == BASE_SYSTEM_EXTRACT_MSG


@pytest.mark.parametrize("response", [{"model": "actual-server-model"}, {}])
def test_trace_distinguishes_requested_and_reported_model(response):
    client = OpenAICompatibleClient("http://localhost:8080/v1", "", "request-id")
    client._append_response_trace(data=response, finish_reason="stop", reasoning_content="", content="{}")
    trace = client.pop_response_traces()[0]
    assert trace["requested_model"] == "request-id"
    assert trace["server_reported_model"] == response.get("model", "")


def test_two_stage_strict_mode_retains_seed_on_wrong_detail(monkeypatch, caplog):
    import cohort_runtime_utils as runtime

    monkeypatch.setenv("COHORT_STRICT_EMX2_IMPORT", "1")
    monkeypatch.setenv("SUBPOPULATION_TWO_STAGE_WORKERS", "1")
    task = load_config(str(ROOT / "config.cohort.toml"),
                       str(ROOT / "prompts/prompts_cohort.toml"))["task_subpopulations"]
    seed = {"name": "Group A", "number_of_participants": 42}
    wrong = {"name": "Group B", "number_of_participants": 17}
    responses = iter([{"subpopulations": [seed]}, {"subpopulations": [wrong]}])
    monkeypatch.setattr(runtime, "extract_fields", lambda *a, **k: next(responses))
    result = runtime._extract_subpopulations_two_stage(
        SimpleNamespace(), "Synthetic paper", task, {}, logging.getLogger(__name__), None,
    )
    assert result == {"subpopulations": [seed]}
    assert "no_matching_identity" in caplog.text
