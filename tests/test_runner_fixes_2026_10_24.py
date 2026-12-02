"""The runner's fingerprint covers what shapes or grades
an attempt and is computed once; API errors are retried; the launcher stops on a signal and on a failed family (one test per property,
every place it holds)."""
import asyncio
import subprocess
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _args(**kw):
    a = dict(model="claude-sonnet-5-5", source="ledger", oracle="oracle_1", max_repairs=3, temperature=None)
    a.update(kw)
    return types.SimpleNamespace(**a)


def test_fingerprint_covers_model_code_and_answer_files_and_is_computed_once():
    from llm_pipeline.stage2_codegen import run_l1 as r
    r._SETTINGS.clear()
    s = r.settings(_args())
    for k in ("model", "gen_code_sha256", "grader_code_sha256", "targets_sha256", "level_targets_sha256", "served_visible_sha256", "data_contract_sha256"):   # two code hashes
        assert s.get(k), k
    assert r.settings(_args(model="claude-opus-5-5"))["model"] == "claude-opus-5-5"
    assert r.settings(_args(oracle="oracle_2"))["targets_sha256"] != s["targets_sha256"]
    r._SETTINGS[("claude-sonnet-5-5", "ledger", "oracle_1")]["gen_code_sha256"] = "frozen"
    assert r.settings(_args())["gen_code_sha256"] == "frozen"        # memoized: what the process started with
    r._SETTINGS.clear()


def test_api_errors_are_retried_then_give_up():
    pytest.importorskip("anthropic")
    import anthropic
    import httpx
    from llm_pipeline.stage2_codegen import run_l1 as r
    calls = {"n": 0}

    class FakeMessages:
        async def create(self, **kw):
            calls["n"] += 1
            raise anthropic.APIConnectionError(request=httpx.Request("POST", "https://x"))

    client = types.SimpleNamespace(messages=FakeMessages())
    orig = asyncio.sleep
    async def nosleep(_):
        return None
    r.asyncio.sleep = nosleep
    try:
        with pytest.raises(r.ApiGaveUp):
            asyncio.run(r.create_with_retry(client, tries=3, model="m"))
    finally:
        r.asyncio.sleep = orig
    assert calls["n"] == 3


def test_launcher_stops_on_a_signal_and_on_a_failed_family():
    t = (ROOT / "tools" / "run_v2_2026_10_24.sh").read_text()
    assert "trap 'echo \"stopped by signal\"; exit 130' INT TERM" in t
    assert '[ "$rc" -eq 0 ] || {' in t and "docker image inspect" in t
    assert subprocess.run(["sh", "-n", str(ROOT / "tools" / "run_v2_2026_10_24.sh")]).returncode == 0


def test_grading_errors_become_crashes_in_both_runners():
    for f in ("run_l1.py", "run_levels.py"):
        s = (ROOT / "llm_pipeline" / "stage2_codegen" / f).read_text()
        assert '"check": "grading"' in s and "the result could not be graded" in s, f
