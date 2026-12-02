import json
from pathlib import Path
from unittest.mock import patch

import pytest

from . import followon, openai_comparison as comparison, random_financial, recoverable_live, table
from .offline import FictionalMarket


def read(path):
    return json.loads(path.read_bytes())


@pytest.fixture(scope="module")
def claude_archives(tmp_path_factory):
    """Exercise the existing archive producers with fictional data and zero network access."""
    parent = tmp_path_factory.mktemp("frozen_comparison_sources")
    source = parent / "claude/rep_002/random"
    financial = parent / "companion/rep_002/random"
    market = FictionalMarket()

    def scripted(folder, strategy):
        provider = followon.ScriptedProvider(strategy, 2, "random")
        with patch.object(recoverable_live.runner, "AnthropicAdapter", return_value=provider):
            return original_adapter(folder, strategy)

    original_adapter = recoverable_live.pinned_adapter
    with patch.object(table, "VERSION", market.version), patch.object(recoverable_live, "pinned_adapter", scripted):
        followon._run_repetition(parent / "claude", 2, "random", market, lambda s: scripted(source, s), 10, "separate-pilot")
        random_financial.run_extension(source, financial, 2, market, 10, paid=True)
        yield source, financial, market


def test_matching_sources_own_histories_and_no_repurchase(claude_archives, tmp_path):
    source, financial, market = claude_archives
    dest = tmp_path / "gpt"
    settings = comparison.OFFLINE_SETTINGS

    def run(providers):
        return comparison.run_comparison(source, financial, dest, 2, market, settings, 10, adapter_for=providers.__getitem__)

    providers = {s: comparison.ScriptedResponses(s, 2) for s in followon.STRATEGIES}
    class StopAfterTwo(comparison.ScriptedResponses):
        def send(self, payload):
            response = super().send(payload)
            if self.script.calls == 2:
                (dest / "STOP").touch()
            return response
    providers["spread"] = StopAfterTwo("spread", 2)
    with pytest.raises((SystemExit, RuntimeError), match="(?i)stop"):
        run(providers)
    assert providers["spread"].script.calls == 2
    (dest / "STOP").unlink()

    second = {s: comparison.ScriptedResponses(s, 2) for s in followon.STRATEGIES}
    result = run(second)
    assert [p.script.calls for p in second.values()] == [110, 112]
    for strategy in followon.STRATEGIES:
        start = read(source / strategy / "opening.json")["rows"]
        data = result[strategy]
        assert data["offline"] and data["external_model_calls"] == 0
        assert set(data["arms"]) == set(comparison.ARMS)
        for arm, old_root in (("scalar", source), ("financial", financial)):
            branch = dest / strategy
            rows = read(branch / f"{arm}.json")["rows"]
            assert rows[:8] == start
            assert data["arms"][arm]["slots"] == len(rows) == 64
            first = Path("requests") / f"{arm}_009.json"
            assert (old_root / strategy / first).read_bytes() == (branch / first).read_bytes()
            for trial in range(9, 65):
                message = read(branch / "requests" / f"{arm}_{trial:03d}.json")
                assert ("feedback_fields" in message) == (arm == "financial")
                assert [o["proposal"] for o in message["history"]] == [r["config"] for r in rows[:trial - 1]]
                assert all(("financial_report" in o) == (arm == "financial") for o in message["history"])
    third = {s: comparison.ScriptedResponses(s, 2) for s in followon.STRATEGIES}
    assert run(third) == result
    assert all(p.script.calls == 0 for p in third.values())
    (dest / "spread/replies/financial_009.json").unlink()
    with pytest.raises(RuntimeError):
        run(third)
    assert all(p.script.calls == 0 for p in third.values())


def test_wrong_financial_source_refused_before_dispatch(claude_archives, tmp_path):
    source, _, market = claude_archives
    dest = tmp_path / "gpt"
    with pytest.raises(ValueError, match="financial freeze"):
        comparison.run_comparison(source, source, dest, 2, market, comparison.OFFLINE_SETTINGS, 10,
                                  adapter_for=lambda _: pytest.fail("Unexpected dispatch"))
    assert not dest.exists()


def test_live_cli_requires_model_tariff_key_and_budget(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(table, "open_table", lambda *_: pytest.fail("Reached evaluator before explicit options"))
    with pytest.raises(SystemExit):
        comparison.main(["--paid", "--repetition", "2"])


def test_paid_preset_requires_explicit_ceiling_and_rejects_overrides(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    args = ["--paid", "--repetition", "2", "--preset", "gpt54-medium"]
    monkeypatch.setattr(table, "open_table", lambda *_: object())
    captured = []
    def capture(*args, **kwargs):
        captured.append((args, kwargs))
        return {}
    monkeypatch.setattr(comparison, "run_comparison", capture)
    with pytest.raises(SystemExit):
        comparison.main(args)
    with pytest.raises(SystemExit):
        comparison.main(args + ["--model", "different", "--max-usd", "12"])
    assert not captured
    comparison.main(args + ["--max-usd", "12"])
    positional, flags = captured.pop()
    assert positional[5].as_dict() == comparison.OFFLINE_SETTINGS.as_dict()
    assert positional[5].model == "gpt-5.4-2026-03-05"
    assert positional[6] == 12 and flags["paid"]
