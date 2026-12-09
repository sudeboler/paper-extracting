"""CPU-only regression tests for preserving metadata after references."""

import pytest
from extract_pipeline import _strip_references_section

BODY = "Methods\n" + "Participants completed the cohort assessments.\n" * 80
REFERENCES = "References\n" + "".join(
    f"{i}. Example, A. A study of health outcomes. Journal 12, 1–9 (2020).\n"
    for i in range(1, 21)
)


def test_trailing_bibliography_still_removed():
    assert _strip_references_section(BODY + REFERENCES) == BODY.rstrip()


@pytest.mark.parametrize("heading", [
    "Acknowledgements", "Funding:", "Author contributions",
    "Data availability", "Declarations", "Supplementary information",
    "Appendix A", "Ethics approval and consent to participate",
])
def test_post_reference_metadata_preserved_verbatim(heading):
    suffix = heading + "\nSource-supported metadata.\nFunding\nGrant ABC.\n"
    result = _strip_references_section(BODY + REFERENCES + suffix)
    assert result == BODY.rstrip() + "\n\n" + suffix
    assert _strip_references_section(result) == result


def test_reference_title_with_funding_word_is_not_heading():
    bibliography = REFERENCES + "21. Example. Funding and health research (2021).\n"
    suffix = "Acknowledgments\nActual acknowledgement.\n"
    assert _strip_references_section(BODY + bibliography + suffix) == BODY.rstrip() + "\n\n" + suffix


def test_ambiguous_short_reference_block_not_removed():
    text = BODY + "References\nA short citation.\nFunding\n" + REFERENCES.replace("References\n", "")
    assert _strip_references_section(text) == text


def test_no_references_unchanged():
    text = BODY + "Funding\nGrant ABC.\n"
    assert _strip_references_section(text) == text
