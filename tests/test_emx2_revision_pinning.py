"""Regression tests for EMX2 source-revision selection."""

import csv
from pathlib import Path

from emx2_dynamic_runtime import _github_refs, build_runtime_registry


PINNED_COMMIT = "1cb350abd1538e0f6d1b0bfea575ea9ad4f85cae"


def test_explicit_commit_never_falls_back(monkeypatch):
    """An immutable commit must be the only permitted GitHub ref."""
    monkeypatch.setenv("MOLGENIS_EMX2_REF", PINNED_COMMIT)

    assert _github_refs() == [PINNED_COMMIT]


def test_unpinned_development_retains_existing_fallback(monkeypatch):
    """Preserve current development-mode source discovery."""
    monkeypatch.delenv("MOLGENIS_EMX2_REF", raising=False)

    assert _github_refs() == ["main", "master"]


STALE_TERM = "UNVERIFIED STALE CACHE TERM"


def _make_source_isolation_fixture(tmp_path):
    """Build a local model with an ontology only in another cache."""
    model_root = tmp_path / "declared_model_root"
    shared = model_root / "data/_models/shared"
    shared.mkdir(parents=True)

    with (shared / "Resources.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "tableName", "tableExtends", "columnName",
            "columnType", "refSchema", "refTable", "profiles",
        ])
        writer.writerow([
            "Resources", "", "id",
            "string", "", "", "UMCGCohortsStaging",
        ])
        writer.writerow([
            "Collections", "Resources", "design",
            "ontology", "CatalogueOntologies",
            "Cohort designs", "UMCGCohortsStaging",
        ])

    cache_root = tmp_path / "unverified_cache"
    cache_root.mkdir()

    cached_file = cache_root / (
        "data___ontologies__Cohort__designs.csv"
    )
    cached_file.write_text(
        f"name\n{STALE_TERM}\n",
        encoding="utf-8",
    )

    assert not (
        model_root / "data/_ontologies/Cohort designs.csv"
    ).exists()

    return model_root, cache_root, cached_file


def _load_design_with_cache(monkeypatch, tmp_path, pinned):
    """Load from controlled local fixtures without network access."""
    model_root, cache_root, cached_file = (
        _make_source_isolation_fixture(tmp_path)
    )

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(
        "MOLGENIS_EMX2_LOCAL_ROOT", str(model_root)
    )
    monkeypatch.setenv("EMX2_LOCAL_ROOT", str(model_root))

    if pinned:
        monkeypatch.setenv("MOLGENIS_EMX2_REF", PINNED_COMMIT)
    else:
        monkeypatch.delenv("MOLGENIS_EMX2_REF", raising=False)

    registry = build_runtime_registry(
        "UMCGCohortsStaging",
        tables=("Resources", "Collections"),
        local_root=str(model_root),
        cache_dir=str(cache_root),
    )

    assert registry["model_source"]["kind"] == "local_root"

    field = registry["tables"]["Collections"]["fields"]["design"]
    return field, cached_file


def test_pinned_root_rejects_unverified_cache(monkeypatch, tmp_path):
    """A pinned run must not substitute an unrelated ontology."""
    field, cached_file = _load_design_with_cache(
        monkeypatch, tmp_path, pinned=True
    )

    assert STALE_TERM not in field.get("allowed_values", [])
    assert field.get("source_path") != str(cached_file.resolve())


def test_unpinned_development_preserves_cache_fallback(
    monkeypatch, tmp_path
):
    """Existing development-mode cache resolution must still work."""
    field, cached_file = _load_design_with_cache(
        monkeypatch, tmp_path, pinned=False
    )

    assert field["allowed_values"] == [STALE_TERM]
    assert Path(field["source_path"]).resolve() == (
        cached_file.resolve()
    )
