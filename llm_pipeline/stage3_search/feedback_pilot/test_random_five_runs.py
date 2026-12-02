"""Check scope, ownership, restoration, and budget without making an external call."""
from pathlib import Path
import json

import pytest

from . import followon, random_five_runs as batch


def test_four_arm_allocation_is_isolated_and_matched_versions():
    legacy = batch.engine_for(1)
    revised = batch.engine_for(4)
    assert followon.ARMS["random"][1] == ("scalar",)
    assert legacy.ARMS["random"] == revised.ARMS["random"] == (batch.LOCAL, batch.MODEL)
    assert legacy.new_prompt is batch.LegacyPrompt and revised.new_prompt is batch.new_prompt
    assert set(batch.REPS) == {1,3,4,5,6} and len(set(batch.REPS)) == len(batch.REPS)
    assert set(batch.REPS[:3]) == set(batch.PRIMARY)
    assert batch.role(3) != batch.role(4)
    assert batch.CAP_USD * len(batch.REPS) == 40


def test_unregistered_random_opening_cannot_be_replaced(tmp_path):
    actual = tmp_path / batch.ARCHIVE / batch.block(5)
    actual.mkdir(parents=True)
    (actual / "run.lock").touch()
    batch.ensure_unclaimed(tmp_path)
    saved = actual / "repetition_05_freeze.json"
    saved.write_text('{"old":true}')
    with pytest.raises(ValueError,match="unregistered"):
        batch.ensure_unclaimed(tmp_path)
    assert saved.read_text()=='{"old":true}'


def test_registered_block_refuses_source_changes_and_pins_both_arms(tmp_path):
    class Evaluator:
        version = "fixture"
    for rep in (1,3):
        for s in followon.STRATEGIES:
            folder = batch.claude_folder(tmp_path,rep) / s
            folder.mkdir(parents=True)
            menu = followon.search.seed_of(followon.MASTER_SEED,s,f"rep_{rep:03d}","settings_order")
            (folder/"manifest.json").write_text(json.dumps({"seeds":{"settings_order":menu},"prompt_version":batch.new_prompt.VERSION}))
        batch.freeze_block(tmp_path,rep,Evaluator())
        dest = tmp_path / batch.ARCHIVE / batch.block(rep)
        record = batch.recovery.read(dest/f"repetition_{rep:02d}_freeze.json")
        assert record["arms"]==list(batch.ARMS) and record["accounting_ceiling_usd"]==8
        for s in followon.STRATEGIES:
            meta=batch.recovery.read(dest/s/"manifest.json")
            assert meta["accounting_ceiling_per_portfolio"]==4 and meta["offline"] is False
            assert meta["opening_source"]=="random" and set(meta["seeds"])=={"settings_order","random_opening","dispatch","random","tpe_random_start"}
            if rep==1:
                assert meta["seeds"]["settings_order"]==batch.legacy_seed(s)
                assert meta["prompt_version"]==batch.LEGACY_VERSION
        batch.freeze_block(tmp_path,rep,Evaluator())
        with followon.repetition_lock(dest),pytest.raises(RuntimeError,match="Another writer"):
            batch.freeze_block(tmp_path,rep,Evaluator())
        (dest/"spread/manifest.json").write_text('{}')
        with pytest.raises(RuntimeError,match="Existing record differs"):
            batch.freeze_block(tmp_path,rep,Evaluator())


def test_stop_targets_only_new_random_blocks(tmp_path):
    series=tmp_path / batch.SERIES
    series.mkdir(parents=True)
    with pytest.raises(ValueError,match="not been frozen"):
        batch.stop(tmp_path)
    (series/"analysis_plan.json").write_text("{}")
    batch.stop(tmp_path)
    assert (series/"STOP").exists()
    assert all((tmp_path/batch.ARCHIVE/batch.block(r)/"STOP").exists() for r in batch.REPS)
    assert not (tmp_path/batch.ARCHIVE/batch.block(2)).exists()
    assert not any((tmp_path/batch.ARCHIVE).glob("*/llm"))


def test_interrupted_two_claude_streams_resume_the_identical_paid_request_sequence(tmp_path):
    from .offline import FictionalMarket
    evaluator = FictionalMarket()
    rep, strategy = 3, "tangency"
    for s in followon.STRATEGIES:
        d = batch.claude_folder(tmp_path,rep) / s
        d.mkdir(parents=True)
        menu = followon.search.seed_of(followon.MASTER_SEED,s,f"rep_{rep:03d}","settings_order")
        (d/"manifest.json").write_text(json.dumps({"seeds":{"settings_order":menu},"prompt_version":batch.new_prompt.VERSION}))
    batch.freeze_block(tmp_path,rep,evaluator)
    dest = tmp_path/batch.ARCHIVE/batch.block(rep)
    engine = batch.engine_for(rep)
    freeze = batch.recovery.read(dest/"repetition_03_freeze.json")
    class StopSoon(followon.ScriptedProvider):
        def send(self,body):
            response = super().send(body)
            if self.calls == 2:
                (dest/"STOP").touch()
            return response
    def journal(provider):
        return batch.recovery.JournalAdapter(dest/strategy, provider)
    first = StopSoon(strategy,rep,"random")
    with pytest.raises(SystemExit, match="stop"):
        engine.run_portfolio(dest,strategy,evaluator,journal(first),freeze)
    before = {p.name:p.read_bytes() for p in (dest/strategy/"replies").glob("*.json")}
    assert len(before)==2
    (dest/"STOP").unlink()
    continued = followon.ScriptedProvider(strategy,rep,"random")
    result = engine.run_portfolio(dest,strategy,evaluator,journal(continued),freeze)
    assert continued.calls==110 and result["external_model_calls"]==112
    assert all((dest/strategy/"replies"/name).read_bytes()==value for name,value in before.items())
    replay = followon.ScriptedProvider(strategy,rep,"random")
    assert engine.run_portfolio(dest,strategy,evaluator,journal(replay),freeze)==result and replay.calls==0
    assert set(result["arms"])==set(batch.ARMS)
