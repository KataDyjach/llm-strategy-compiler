import json

import pytest

from .followon import ARMS, STRATEGIES, ScriptedProvider, run_repetition
from .offline import FictionalMarket


def read(path):
    return json.loads(path.read_bytes())


@pytest.mark.parametrize("opening", ["llm", "random"])
def test_two_repetitions_archive_seven_routes_and_resume_each_safely(tmp_path, opening):
    evaluator = FictionalMarket()
    openings = []
    for rep in (2, 3):
        branch = tmp_path / f"rep_{rep:03d}" / opening
        scripts = {s: ScriptedProvider(s, rep, opening) for s in STRATEGIES}
        result = run_repetition(tmp_path, rep, opening, evaluator, scripts.__getitem__)
        freeze = read(branch / f"repetition_{rep:02d}_freeze.json")
        assert freeze["excluded_from_production"] is True
        assert freeze["table_version"] == evaluator.version and freeze["offline"] is True
        expected_arms = set(ARMS[opening][0] + ARMS[opening][1])
        for strategy in STRATEGIES:
            folder = branch / strategy
            saved_start = read(folder / "opening.json")
            n = 113 if opening == "llm" else 56
            assert scripts[strategy].calls == n == result[strategy]["simulated_usage"]["calls"]
            assert result[strategy]["external_model_calls"] == result[strategy]["actual_api_cost_usd"] == 0
            assert len(saved_start["rows"]) == 8 and set(result[strategy]["arms"]) == expected_arms
            assert (folder / "requests/opening_001.json").exists() is (opening == "llm")
            for arm in expected_arms:
                ledger = read(folder / f"{arm}.json")
                assert len(ledger["rows"]) == 64
                assert ledger["opening_digest"] == saved_start["digest"]
                assert [r["proposal"] for r in ledger["rows"][:8]] == [r["proposal"] for r in saved_start["rows"]]
                assert result[strategy]["arms"][arm]["opening"]["end_slot"] == 8

            scalar = read(folder / "requests/scalar_009.json")
            assert [r["proposal"] for r in scalar["history"]] == [r["config"] for r in saved_start["rows"]]
            assert all("score" in r and "financial_report" not in r for r in scalar["history"])
            if opening == "llm":
                expanded = read(folder / "requests/financial_009.json")
                assert all("financial_report" in r for r in expanded["history"])
            else:
                assert not list((folder / "requests").glob("financial_*.json"))

        openings.append(read(branch / "spread/opening.json"))
        replay = {s: ScriptedProvider(s, rep, opening) for s in STRATEGIES}
        assert run_repetition(tmp_path, rep, opening, evaluator, replay.__getitem__) == result
        assert all(adapter.calls == 0 for adapter in replay.values())
    assert openings[0]["opening_id"] != openings[1]["opening_id"]
    assert openings[0]["digest"] != openings[1]["digest"]


def test_stop_and_resume_keeps_each_request_once_and_all_prior_trials(tmp_path):
    evaluator = FictionalMarket()
    folder = tmp_path / "rep_002/llm"
    class StopAfterTwo(ScriptedProvider):
        def send(self, body):
            answer = super().send(body)
            if self.strategy == "spread" and self.calls == 2:
                (folder / "STOP").touch()
            return answer

    with pytest.raises(SystemExit, match="Graceful stop"):
        run_repetition(tmp_path, 2, "llm", evaluator, lambda s: StopAfterTwo(s, 2, "llm"))
    receipts = {p.name: p.read_bytes() for p in (folder / "spread/replies").glob("*.json")}
    assert len(receipts) == 2
    (folder / "STOP").unlink()
    adapters = {s: ScriptedProvider(s, 2, "llm") for s in STRATEGIES}
    result = run_repetition(tmp_path, 2, "llm", evaluator, adapters.__getitem__)
    assert adapters["spread"].calls == 111 and adapters["tangency"].calls == 113
    assert all((folder / "spread/replies" / name).read_bytes() == data for name, data in receipts.items())
    uninterrupted = run_repetition(tmp_path / "independent", 2, "llm", evaluator,
                                   lambda s: ScriptedProvider(s, 2, "llm"))
    assert uninterrupted == result
    for strategy in STRATEGIES:
        for arm in result[strategy]["arms"]:
            other = tmp_path / "independent/rep_002/llm" / strategy / f"{arm}.json"
            assert (folder / strategy / f"{arm}.json").read_bytes() == other.read_bytes()


def test_refuses_live_or_unmarked_adapter_before_first_call(tmp_path):
    class Unmarked:
        def send(self, body):
            pytest.fail("Unmarked adapter was used")

    with pytest.raises(ValueError, match="explicitly offline"):
        run_repetition(tmp_path, 2, "llm", FictionalMarket(), lambda s: Unmarked())


def test_live_entry_requires_explicit_opt_in_and_has_separate_storage(monkeypatch):
    from . import followon, followon_live
    assert followon_live.LIVE_ARCHIVE != followon.ARCHIVE
    monkeypatch.setattr(followon_live.table, "open_table", lambda *args: pytest.fail("Unexpected live evaluator"))
    flags = ["--opening", "llm", "--repetition", "2", "--portfolio", "both", "--max-usd", "5",
             "--purpose", "separate-pilot"]
    with pytest.raises(SystemExit):
        followon_live.main(flags)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(SystemExit):
        followon_live.main(["--paid", *flags])


def test_live_scope_is_frozen_before_dispatch_and_mismatched_restart_is_refused(tmp_path):
    from .followon import freeze_repetition
    root = tmp_path / "live"
    root.mkdir()
    evaluator = FictionalMarket()
    freeze = freeze_repetition(root, 2, "llm", evaluator, 7.5, "separate-pilot")
    assert freeze["offline"] is False and freeze["excluded_from_production"] is True
    assert freeze["accounting_ceiling_usd"] == 7.5
    assert set(freeze["portfolio_manifest_sha256"]) == set(STRATEGIES)
    for s in STRATEGIES:
        manifest = read(root / s / "manifest.json")
        assert manifest["accounting_ceiling_per_portfolio"] == 3.75
        assert manifest["opening_source"] == "llm" and manifest["repetition"] == 2
        assert manifest["adapter"] == "Claude Messages API"
    with pytest.raises(RuntimeError, match="Existing record differs"):
        freeze_repetition(root, 2, "llm", evaluator, 9, "separate-pilot")
    with pytest.raises(RuntimeError, match="Existing record differs"):
        freeze_repetition(root, 2, "llm", evaluator, 7.5, "confirmatory")
    assert not list(root.glob("*/intents/*"))
