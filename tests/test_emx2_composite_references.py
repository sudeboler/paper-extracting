import pytest

from main_cohort import _expand_collection_composite_refs


def _registry():
    return {
        "tables": {
            "Collections": {
                "fields": {
                    "contact point": {
                        "column_type": "ref",
                        "ref_table": "Contacts",
                    },
                    "publisher": {
                        "column_type": "ref",
                        "ref_table": "Organisations",
                    },
                    "creator": {
                        "column_type": "ref_array",
                        "ref_table": "Organisations",
                    },
                },
            },
            "Contacts": {
                "fields": {
                    "resource": {"key": "1"},
                    "first name": {"key": "1"},
                    "last name": {"key": "1"},
                },
            },
            "Organisations": {
                "fields": {
                    "resource": {"key": "1"},
                    "id": {"key": "1"},
                    "name": {"key": ""},
                },
            },
        },
    }


COLUMNS = ["id", "name", "contact point", "publisher", "creator"]


def _expand(collection, contacts=None, organisations=None):
    rows, columns = _expand_collection_composite_refs(
        [collection],
        collection_columns=COLUMNS,
        contact_rows=contacts or [],
        organisation_rows=organisations or [],
        registry=_registry(),
    )
    return rows[0], columns


@pytest.mark.parametrize(
    "creators",
    [
        '["UMCG", "MRC"]',
        "UMCG,MRC",
    ],
)
def test_complete_references_and_multiple_creators(creators):
    collection = {
        "id": "Study X",
        "name": "Example Study",
        "contact point": "Luca Ronfani",
        "publisher": "UMCG",
        "creator": creators,
    }
    contacts = [
        {
            "resource": "Study X",
            "first name": "Luca",
            "last name": "Ronfani",
        },
    ]
    organisations = [
        {"resource": "Study X", "id": "UMCG", "name": "University Medical Center Groningen"},
        {"resource": "Study X", "id": "MRC", "name": "Medical Research Council"},
    ]

    row, columns = _expand(collection, contacts, organisations)

    assert row["contact point.resource"] == "Study X"
    assert row["contact point.first name"] == "Luca"
    assert row["contact point.last name"] == "Ronfani"

    assert row["publisher.resource"] == "Study X"
    assert row["publisher.id"] == "UMCG"

    assert row["creator.resource"] == "Study X,Study X"
    assert row["creator.id"] == "UMCG,MRC"

    assert row["id"] == "Study X"
    assert row["name"] == "Example Study"
    assert collection["contact point"] == "Luca Ronfani"

    assert "contact point" not in columns
    assert "publisher" not in columns
    assert "creator" not in columns

    for reference in ("contact point", "publisher", "creator"):
        assert reference not in row


def test_ambiguous_and_cross_resource_matches_are_not_exported():
    collection = {
        "id": "Study X",
        "contact point": "Jane Doe",
        "publisher": "Repeated Organisation",
        "creator": "Unknown Organisation",
    }
    contacts = [
        {
            "resource": "Different Study",
            "first name": "Jane",
            "last name": "Doe",
        },
    ]
    organisations = [
        {
            "resource": "Study X",
            "id": "ORG1",
            "name": "Repeated Organisation",
        },
        {
            "resource": "Study X",
            "id": "ORG2",
            "name": "Repeated Organisation",
        },
    ]

    row, _ = _expand(collection, contacts, organisations)

    for column in (
        "contact point.resource",
        "contact point.first name",
        "contact point.last name",
        "publisher.resource",
        "publisher.id",
        "creator.resource",
        "creator.id",
    ):
        assert row[column] == ""


def test_composite_headers_are_created_in_correct_order():
    row, columns = _expand({"id": "Study X"})

    assert columns == [
        "id",
        "name",
        "contact point.resource",
        "contact point.first name",
        "contact point.last name",
        "publisher.resource",
        "publisher.id",
        "creator.resource",
        "creator.id",
    ]

    assert row["id"] == "Study X"


def test_dynamic_postprocessor_preserves_composite_key_headers(tmp_path):
    """Composite reference columns survive Excel writing and normalization."""
    import pandas as pd
    from openpyxl import load_workbook
    from fix_molgenis_staging_types_dynamic import fix_workbook_dynamic

    contacts = [{
        "resource": "Study X",
        "first name": "Luca",
        "last name": "Ronfani",
    }]
    organisations = [
        {"resource": "Study X", "id": "UMCG", "name": "University Medical Center Groningen"},
        {"resource": "Study X", "id": "MRC", "name": "Medical Research Council"},
    ]
    collection = {
        "id": "Study X",
        "name": "Example Study",
        "contact point": "Luca Ronfani",
        "publisher": "UMCG",
        "creator": "UMCG,MRC",
    }

    row, columns = _expand(collection, contacts, organisations)
    path = tmp_path / "composite_references.xlsx"

    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        pd.DataFrame([row], columns=columns).to_excel(
            writer, sheet_name="Collections", index=False,
        )
        pd.DataFrame(contacts).to_excel(
            writer, sheet_name="Contacts", index=False,
        )
        pd.DataFrame(organisations).to_excel(
            writer, sheet_name="Organisations", index=False,
        )

    fix_workbook_dynamic(
        input_path=path,
        output_path=path,
        registry=_registry(),
        llm_client=None,
    )

    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        values = list(workbook["Collections"].values)
        headers = list(values[0])
        result = dict(zip(headers, values[1]))

        assert headers == columns
        assert result["id"] == "Study X"
        assert result["name"] == "Example Study"

        assert result["contact point.resource"] == "Study X"
        assert result["contact point.first name"] == "Luca"
        assert result["contact point.last name"] == "Ronfani"

        assert result["publisher.resource"] == "Study X"
        assert result["publisher.id"] == "UMCG"

        assert result["creator.resource"] == "Study X,Study X"
        assert result["creator.id"] == "UMCG,MRC"

        assert "contact point" not in headers
        assert "publisher" not in headers
        assert "creator" not in headers
    finally:
        workbook.close()
