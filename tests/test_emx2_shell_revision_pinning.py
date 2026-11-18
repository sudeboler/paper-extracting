"""Offline behavioral tests for EMX2 shell revision selection."""

import os
import re
import subprocess
from pathlib import Path

import pytest


PIN = "1cb350abd1538e0f6d1b0bfea575ea9ad4f85cae"
REL_PATH = "data/_ontologies/Cohort designs.csv"
REPO = "molgenis/molgenis-emx2"

WRAPPER = (
    Path(__file__).resolve().parents[1]
    / "src/run_cluster_cohort.sh"
)

MOCK_SHELL = r"""
set -euo pipefail

status_event() {
    :
}

curl() {
    local url=""
    local output=""

    while [[ $# -gt 0 ]]; do
        case "$1" in
            -o)
                output="$2"
                shift 2
                ;;
            -*)
                shift
                ;;
            *)
                url="$1"
                shift
                ;;
        esac
    done

    printf '%s\n' "$url" >> "$CALL_LOG"

    if [[ "$url" == *"/${MOCK_SUCCESS_REF}/"* ]]; then
        printf 'name\nMock value\n' > "$output"
        return 0
    fi

    return 22
}
"""


def fetch_function_source():
    """Extract one shell function without sourcing the cluster runner."""
    source = WRAPPER.read_text(encoding="utf-8")
    match = re.search(
        r"(?ms)^fetch_emx2_csv\(\) \{\n.*?^\}",
        source,
    )

    assert match is not None, "Fetch function not found"
    return match.group(0)


def exercise_fetch(tmp_path, requested_ref, successful_ref):
    """Run only the fetch function using a network-free curl mock."""
    cache = tmp_path / "cache"
    log = tmp_path / "curl_urls.txt"

    env = {
        **os.environ,
        "AUTO_FETCH_EMX2_ONTOLOGIES": "1",
        "MOLGENIS_EMX2_REPO": REPO,
        "MOLGENIS_EMX2_REF": requested_ref,
        "EMX2_CACHE_DIR": str(cache),
        "EMX2_REPO_ROOT": str(cache / "repo"),
        "CALL_LOG": str(log),
        "MOCK_SUCCESS_REF": successful_ref,
    }

    script = (
        MOCK_SHELL
        + "\n"
        + fetch_function_source()
        + '\nfetch_emx2_csv "'
        + REL_PATH
        + '"\n'
    )

    result = subprocess.run(
        ["bash", "--noprofile", "--norc", "-c", script],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )

    urls = (
        log.read_text(encoding="utf-8").splitlines()
        if log.exists()
        else []
    )

    return result, urls, cache


def expected_url(ref):
    return (
        f"https://raw.githubusercontent.com/"
        f"{REPO}/{ref}/"
        "data/_ontologies/Cohort%20designs.csv"
    )


def test_pinned_commit_never_attempts_main(tmp_path):
    """Unavailable pinned files must not trigger another revision."""
    _, urls, _ = exercise_fetch(tmp_path, PIN, "main")

    assert urls == [expected_url(PIN)]


def test_pinned_commit_can_fetch_its_own_file(tmp_path):
    """A successful pinned fetch must use the requested revision."""
    result, urls, cache = exercise_fetch(tmp_path, PIN, PIN)

    assert result.returncode == 0, result.stderr
    assert urls == [expected_url(PIN)]
    assert (cache / "repo" / REL_PATH).is_file()


def test_unpinned_main_fetch_remains_supported(tmp_path):
    """The existing unpinned development workflow must still work."""
    result, urls, cache = exercise_fetch(
        tmp_path, "main", "main"
    )

    assert result.returncode == 0, result.stderr
    assert urls == [expected_url("main")]
    assert (cache / "repo" / REL_PATH).is_file()


@pytest.fixture(
    params=("run_cluster_cohort.sh", "run_vaxtron_cohort.sh"),
    ids=("nibbler", "vaxtron"),
    autouse=True,
)
def _select_runner_for_tests(request, monkeypatch):
    """Exercise each existing regression against both shell runners."""
    wrapper = (
        Path(__file__).resolve().parents[1]
        / "src"
        / request.param
    )
    assert wrapper.is_file()
    monkeypatch.setitem(globals(), "WRAPPER", wrapper)
