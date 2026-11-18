"""Offline tests for EMX2 shared-model revision selection."""

import os
import re
import subprocess
from pathlib import Path

import pytest


PIN = "1cb350abd1538e0f6d1b0bfea575ea9ad4f85cae"
REPO = "molgenis/molgenis-emx2"
MODEL_PATH = "data/_models/shared/Resources.csv"

API_BASE = (
    f"https://api.github.com/repos/{REPO}"
    "/contents/data/_models/shared"
)

WRAPPER = (
    Path(__file__).resolve().parents[1]
    / "src/run_cluster_cohort.sh"
)


MOCK_SHELL = r"""
set -euo pipefail

status_event() {
    :
}

fetch_emx2_csv() {
    printf '%s\n' "$1" >> "$FETCH_LOG"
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

    if [[ "$url" == "${MOCK_API_BASE}?ref=${MOCK_SUCCESS_REF}" ]]; then
        printf '%s\n' \
          '[{"type":"file","path":"data/_models/shared/Resources.csv"}]' \
          > "$output"
        return 0
    fi

    return 22
}
"""


def sync_function_source():
    """Extract the actual function without executing the runner."""
    source = WRAPPER.read_text(encoding="utf-8")
    match = re.search(
        r"(?ms)^sync_emx2_shared_model_dir\(\) \{\n.*?^\}",
        source,
    )
    assert match is not None, "Shared-model function missing"
    return match.group(0)


def run_sync(tmp_path, requested_ref, success_ref):
    """Exercise synchronization using a mocked network response."""
    cache = tmp_path / "cache"
    call_log = tmp_path / "api_calls.txt"
    fetch_log = tmp_path / "model_fetches.txt"

    env = {
        **os.environ,
        "AUTO_FETCH_EMX2_ONTOLOGIES": "1",
        "MOLGENIS_EMX2_REPO": REPO,
        "MOLGENIS_EMX2_REF": requested_ref,
        "EMX2_CACHE_DIR": str(cache),
        "CALL_LOG": str(call_log),
        "FETCH_LOG": str(fetch_log),
        "MOCK_API_BASE": API_BASE,
        "MOCK_SUCCESS_REF": success_ref,
    }

    script = "\n".join((
        MOCK_SHELL,
        sync_function_source(),
        "sync_emx2_shared_model_dir",
        "",
    ))

    result = subprocess.run(
        ["bash", "--noprofile", "--norc", "-c", script],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )

    calls = (
        call_log.read_text(encoding="utf-8").splitlines()
        if call_log.is_file()
        else []
    )

    fetches = (
        fetch_log.read_text(encoding="utf-8").splitlines()
        if fetch_log.is_file()
        else []
    )

    return result, calls, fetches


def test_pinned_index_never_falls_back_to_main(tmp_path):
    """An unavailable pinned index must not use main."""
    _, calls, fetches = run_sync(tmp_path, PIN, "main")

    assert calls == [f"{API_BASE}?ref={PIN}"]
    assert fetches == []


def test_pinned_index_can_use_pinned_contents(tmp_path):
    """A successful pinned index resolves its declared model."""
    result, calls, fetches = run_sync(tmp_path, PIN, PIN)

    assert result.returncode == 0, result.stderr
    assert calls == [f"{API_BASE}?ref={PIN}"]
    assert fetches == [MODEL_PATH]


def test_unpinned_main_index_is_supported(tmp_path):
    """Keep existing development-mode behavior."""
    result, calls, fetches = run_sync(
        tmp_path, "main", "main"
    )

    assert result.returncode == 0, result.stderr
    assert calls == [f"{API_BASE}?ref=main"]
    assert fetches == [MODEL_PATH]


def test_unpinned_master_fallback_is_preserved(tmp_path):
    """Development mode may fall back when main fails."""
    result, calls, fetches = run_sync(
        tmp_path, "main", "master"
    )

    assert result.returncode == 0, result.stderr
    assert calls == [
        f"{API_BASE}?ref=main",
        f"{API_BASE}?ref=master",
    ]
    assert fetches == [MODEL_PATH]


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
