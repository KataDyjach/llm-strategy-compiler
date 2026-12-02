"""Full three-block release with temporary synthetic bonds, no live model or project results."""
import hashlib
from pathlib import Path

import pytest
from threadpoolctl import threadpool_limits

from llm_pipeline.stage3_search.evaluator import config as C, data, interface, synthetic
from llm_pipeline.stage3_search.evaluator.validate_reference import ref_config
from llm_pipeline.stage3_search.feedback_pilot import claude_three_heldout as operator
from llm_pipeline.stage3_search.feedback_pilot import recoverable_live, recovery
from llm_pipeline.stage3_search.later import engine
from llm_pipeline.stage3_search.later.test_selection import make_synthetic_archive, put

series = operator.series


def test_refuses_early_concurrent_and_unplanned_release(tmp_path, monkeypatch):
    monkeypatch.setattr(operator.table, "open_table", lambda _: pytest.fail("attempted to open table"))
    monkeypatch.setattr(engine, "load_later_panel", lambda _: pytest.fail("attempted to open later panel"))
    with pytest.raises(ValueError, match="not all finished"):
        operator.release(tmp_path)
    assert list(tmp_path.iterdir()) == []
    folder = tmp_path / series.SERIES
    folder.mkdir(parents=True)
    put(folder / "search_results.json", {})
    put(folder / "cohort_plan.json", {})
    with operator.followon.repetition_lock(folder), pytest.raises(RuntimeError, match="Another writer owns"):
        operator.release(tmp_path)
    with pytest.raises(ValueError, match="Cohort differs"):
        operator.release(tmp_path)
    assert not (tmp_path / operator.OUTPUT).exists()


def prepare_cohort(root, evaluator):
    plan = series.cohort()
    records = {}
    for block in plan["blocks"]:
        rep = block["replicate"]
        mock_plan, _ = make_synthetic_archive(root, replicate=rep, evaluator=evaluator)
        source = root / mock_plan["blocks"][0]["directory"]
        archive = root / block["directory"]
        archive.parent.mkdir(parents=True)
        source.rename(archive)
        freeze_file = archive / f"repetition_{rep:02d}_freeze.json"
        freeze = recovery.read(freeze_file)
        freeze.update(block_id=block["block"], protocol_role=series.ROLE, offline=False,
                      opening_source="llm", excluded_from_production=False)
        records[rep] = {}
        for strategy in operator.followon.STRATEGIES:
            folder = archive / strategy
            manifest = recovery.read(folder / "manifest.json")
            manifest.update(block=block["block"], purpose=series.ROLE)
            freeze["portfolio_manifest_sha256"][strategy] = put(folder / "manifest.json", manifest)
            doc = recovery.read(folder / "result.json")
            doc["purpose"] = series.ROLE
            put(folder / "result.json", doc)
            records[rep][strategy] = doc
        stamp = put(freeze_file, freeze)
        put(archive / "dispatch_protocol.json", dict(version=1, freeze_sha256=stamp,
            sources={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in map(Path, (recoverable_live.__file__, recovery.__file__))}))
    folder = root / series.SERIES
    folder.mkdir(parents=True)
    put(folder / "analysis_plan.json", dict(**series.SUMMARY_PLAN, evaluator=evaluator.version,
                                          operator_sha256=operator.followon.file_digest(series.__file__)))
    put(folder / "cohort_plan.json", plan)
    put(folder / "search_results.json", dict(repetitions=list(series.REPS), portfolios=series.analyze(records)))


def test_three_block_release_reuse_and_changed_report(tmp_path, monkeypatch, capsys):
    for k in operator.THREADS:
        monkeypatch.setenv(k, "1")
    with threadpool_limits(limits=1):
        monkeypatch.setattr(synthetic, "NAMES", synthetic.NAMES + [f"fixture_{i}" for i in range(19)])
        ranked, raw = synthetic.frames(engine.LATER, n_bonds=110, n_chars=29, seed=147)
        (tmp_path / "results").mkdir()
        ranked.to_parquet(tmp_path / C.PANEL_RANKED, index=False)
        raw.to_parquet(tmp_path / C.PANEL_UNRANKED, index=False)
        panel = data.load_search_panel(tmp_path)
        evaluator = interface.BondEvaluator(tmp_path / "search", panel=panel)
        prepare_cohort(tmp_path, evaluator)
        for strategy in ("spread", "tangency"):
            for i in range(10):
                evaluator(strategy, ref_config(strategy, 5, i / 10))
        frozen = interface.BondEvaluator(tmp_path / "search", panel=panel, read_only=True)
        def search_table(root):
            assert root == tmp_path
            return frozen
        monkeypatch.setattr(operator.table, "VERSION", frozen.version)
        monkeypatch.setattr(operator.table, "open_table", search_table)
        monkeypatch.setattr(C, "ROOT", tmp_path)
        opened = []
        original_loader = engine.load_later_panel
        saved = tmp_path / series.SERIES
        output = tmp_path / operator.OUTPUT
        def open_fixture(root):
            assert root == tmp_path
            digest = recovery.read(saved / "heldout_selection_receipt.json")["selection_lock_sha256"]
            assert digest == operator.followon.file_digest(output / "selection_lock.json")
            opened.append(root)
            return original_loader(root)  # parquet files above contain only simulated returns
        monkeypatch.setattr(engine, "load_later_panel", open_fixture)
        operator.release(tmp_path)
        report_path = output / "heldout_report.json"
        report = recovery.read(report_path)
        assert len(report["selections"]) == 96 and len(report["references"]) == 4
        assert sum(row["checkpoint"] == 64 for row in report["selections"]) == 24
        assert recovery.read(saved / "heldout_report_receipt.json")["report_sha256"] == operator.followon.file_digest(report_path)
        operator.release(tmp_path)
        assert opened == [tmp_path] and "Later Sharpe" in capsys.readouterr().out
        stamp = report["selection_lock_sha256"]
        lock = operator.selection.read_lock(output / "selection_lock.json", stamp)
        report["uncertainty"]["spread"]["contrasts"].pop()
        with pytest.raises(ValueError, match="Incomplete paired"):
            operator.verify_report(report, lock, stamp)
        with report_path.open("ab") as stream:
            stream.write(b"\n")
        with pytest.raises(RuntimeError, match="Existing recovery record differs"):
            operator.release(tmp_path)
        assert opened == [tmp_path]
