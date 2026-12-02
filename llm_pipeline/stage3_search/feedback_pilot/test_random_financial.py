import hashlib
import json
import shutil
from unittest.mock import patch

import pytest

from . import followon, random_financial, recoverable_live, rich, table
from .offline import FictionalMarket


def read(path):
    return json.loads(path.read_bytes())


def fingerprints(folder):
    return {p.relative_to(folder): hashlib.sha256(p.read_bytes()).digest()
            for p in folder.rglob("*") if p.is_file()}


@pytest.fixture(scope="module")
def completed_source(tmp_path_factory):
    # Exercise the real three-arm archive writer with a fictional market and a local provider.
    parent = tmp_path_factory.mktemp("three-arm-source")
    folder = parent / "rep_002/random"
    evaluator = FictionalMarket()

    def scripted_journal(strategy):
        provider = followon.ScriptedProvider(strategy, 2, "random")
        with patch.object(recoverable_live.runner, "AnthropicAdapter", return_value=provider):
            return recoverable_live.pinned_adapter(folder, strategy)

    followon._run_repetition(parent, 2, "random", evaluator, scripted_journal, 10, "separate-pilot")
    return folder, evaluator


@pytest.fixture
def source(completed_source, monkeypatch):
    folder, evaluator = completed_source
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(table, "VERSION", evaluator.version)
    return folder, evaluator


def test_missing_arm_reuses_both_openings_and_replays_without_dispatch(source, tmp_path):
    original, evaluator = source
    hashes = fingerprints(original)
    dest = tmp_path / "companion"
    provider = {s: followon.ScriptedProvider(s, 2, "random") for s in followon.STRATEGIES}
    result = random_financial.run_extension(original, dest, 2, evaluator, 10, adapter_for=provider.__getitem__)
    for s in followon.STRATEGIES:
        opening = read(original / s / "opening.json")
        branch = dest / s
        ledger = read(branch / "financial.json")
        assert ledger["opening_digest"] == opening["digest"]
        assert ledger["opening_id"] == opening["opening_id"]
        assert ledger["rows"][:8] == opening["rows"]
        assert set(result[s]["arms"]) == {"financial"}
        assert result[s]["arms"]["financial"]["slots"] == 64
        assert result[s]["actual_api_cost_usd"] == result[s]["external_model_calls"] == 0
        assert provider[s].calls == 56
        assert {p.stem for p in (branch / "requests").glob("*.json")} == {
            f"financial_{trial:03d}" for trial in range(9, 65)}
        for trial in range(9, 65):
            request = read(branch / "requests" / f"financial_{trial:03d}.json")
            assert request["feedback_fields"] == rich.REPORT_DEFINITION
            expected = ledger["rows"][:trial - 1]
            assert [row["proposal"] for row in request["history"]] == [row["config"] for row in expected]
            for shown, saved in zip(request["history"], expected, strict=True):
                assert shown["slot"] == saved["slot"]
                assert shown["score"] == f"{saved['score_millionths'] / 1e6:.6f}"
                assert shown["financial_report"] == rich.financial_report(evaluator.private_record(s, saved["config"]))
    replay = {s: followon.ScriptedProvider(s, 2, "random") for s in followon.STRATEGIES}
    assert random_financial.run_extension(original, dest, 2, evaluator, 10, adapter_for=replay.__getitem__) == result
    assert all(p.calls == 0 for p in replay.values())
    assert fingerprints(original) == hashes

    # Simulate losing all dispatch evidence for the final trial of a completed companion.
    for subdir in ("replies", "intents", "requests"):
        (dest / "spread" / subdir / "financial_064.json").unlink()
    with pytest.raises(RuntimeError, match="missing"):
        random_financial.run_extension(original, dest, 2, evaluator, 10, adapter_for=replay.__getitem__)
    assert all(p.calls == 0 for p in replay.values())


@pytest.mark.parametrize("alteration", ["other_opening", "changed_score", "short_run", "different_repetition"])
def test_invalid_source_is_refused_before_work_on_either_portfolio(source, tmp_path, alteration):
    original, evaluator = source
    copied = tmp_path / "rep_002/random"
    shutil.copytree(original, copied)
    branch = copied / "tangency"
    rep = 2
    if alteration == "other_opening":
        shutil.copyfile(copied / "spread/opening.json", branch / "opening.json")
    elif alteration == "changed_score":
        path = branch / "opening.json"
        saved = read(path)
        saved["rows"][0]["score_millionths"] += 1
        path.write_text(json.dumps(saved))
    elif alteration == "short_run":
        path = branch / "result.json"
        summary = read(path)
        summary["arms"]["scalar"]["slots"] -= 1
        path.write_text(json.dumps(summary))
    else:
        rep = 3
        (copied / "repetition_02_freeze.json").rename(copied / "repetition_03_freeze.json")
    dest = tmp_path / "companion"
    with pytest.raises(ValueError):
        random_financial.run_extension(copied, dest, rep, evaluator, 10,
                                      adapter_for=lambda _: pytest.fail("reached provider"))
    assert not dest.exists()


def test_source_and_destination_must_be_separate(source):
    original, evaluator = source
    for dest in (original, original / "extra", original.parent):
        with pytest.raises(ValueError, match="separate"):
            random_financial.run_extension(original, dest, 2, evaluator, 10)
