"""Regression tests for Collections ontology dependencies."""

import csv
import re
import subprocess
import sys
from pathlib import Path

import emx2_dynamic_runtime as emx2


PROFILE = "UMCGCohortsStaging"

ONTOLOGIES = {
    "type": ("ontology_array", "Resource types"),
    "cohort type": ("ontology_array", "Cohort study types"),
    "design": ("ontology", "Cohort designs"),
    "data collection type": (
        "ontology_array", "Cohort collection types"
    ),
    "informed consent type": (
        "ontology", "Informed consent types"
    ),
    "data access conditions": (
        "ontology_array", "Data access conditions"
    ),
    "data use conditions": (
        "ontology_array", "Data use conditions"
    ),
    "release type": ("ontology", "Release types"),
}


def expected_paths():
    return {
        f"data/_ontologies/{table}.csv"
        for _, table in ONTOLOGIES.values()
    }


def make_fixture(tmp_path):
    """Create a minimal local profile with synthetic ontologies."""
    root = tmp_path
    shared = root / "data/_models/shared"
    shared.mkdir(parents=True)

    with (shared / "Resources.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "tableName", "tableExtends", "columnName",
            "columnType", "refSchema", "refTable", "profiles"
        ])
        writer.writerow([
            "Resources", "", "id",
            "string", "", "", PROFILE
        ])

        for field, (datatype, table) in ONTOLOGIES.items():
            writer.writerow([
                "Collections", "Resources", field,
                datatype, "CatalogueOntologies", table, PROFILE
            ])

        writer.writerow([
            "Collections", "Resources", "excluded field",
            "string", "", "", "OtherProfile"
        ])

    for relative_path in expected_paths():
        path = root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "name\nSynthetic allowed value\n",
            encoding="utf-8",
        )

    return root


def test_extraction_table_selection_is_preserved():
    assert "Collections" not in emx2.COHORT_RUNTIME_TABLES
    assert emx2.COHORT_DEPENDENCY_TABLES == (
        *emx2.COHORT_RUNTIME_TABLES,
        "Collections",
    )
    assert len(emx2.COHORT_DEPENDENCY_TABLES) == len(
        set(emx2.COHORT_DEPENDENCY_TABLES)
    )


def test_all_collection_dependencies_are_discovered(tmp_path):
    root = make_fixture(tmp_path)

    original = set(emx2.required_fetch_paths(
        PROFILE,
        tables=emx2.COHORT_RUNTIME_TABLES,
        local_root=str(root),
    ))

    corrected = set(emx2.required_fetch_paths(
        PROFILE,
        tables=emx2.COHORT_DEPENDENCY_TABLES,
        local_root=str(root),
    ))

    assert corrected - original == expected_paths()
    assert not original - corrected

    assert emx2.profile_model_paths(
        PROFILE, local_root=str(root)
    ) == ["data/_models/shared/Resources.csv"]


def test_registry_resolves_fields_and_allowed_values(tmp_path):
    root = make_fixture(tmp_path)

    registry = emx2.build_runtime_registry(
        PROFILE,
        tables=emx2.COHORT_DEPENDENCY_TABLES,
        local_root=str(root),
    )

    collection = registry["tables"]["Collections"]
    fields = collection["fields"]

    assert collection["extends"] == "Resources"
    assert "id" in fields
    assert "excluded field" not in fields

    for field, (datatype, table) in ONTOLOGIES.items():
        meta = fields[field]

        assert meta["column_type"] == datatype
        assert meta["ref_schema"] == "CatalogueOntologies"
        assert meta["ref_table"] == table
        assert meta["allowed_values"] == [
            "Synthetic allowed value"
        ]
        assert meta["source_rel_path"] in expected_paths()


def test_cli_and_preflight_use_correct_dependencies(tmp_path):
    root = make_fixture(tmp_path)

    result = subprocess.run(
        [
            sys.executable,
            "-B",
            str(Path(emx2.__file__).resolve()),
            "required-paths",
            "--mode", "cohort",
            "--profile", PROFILE,
            "--local-root", str(root),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert set(result.stdout.splitlines()) == expected_paths()

    wrapper = (
        Path(__file__).resolve().parents[1]
        / "src/run_cluster_cohort.sh"
    ).read_text(encoding="utf-8")

    assert re.search(
        r"registry\s*=\s*build_runtime_registry\("
        r"\s*profile,\s*tables=COHORT_DEPENDENCY_TABLES,",
        wrapper,
    )
