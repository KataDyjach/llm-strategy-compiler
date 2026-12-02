"""Exercise the command path with simulated bonds, a real IPCA fit and a fictional search archive."""
import csv
import io
import json

import pytest
from threadpoolctl import threadpool_limits

from llm_pipeline.stage3_search.evaluator import config as C, data, interface, synthetic
from llm_pipeline.stage3_search.evaluator.validate_reference import ref_config
from . import __main__ as cli
from . import engine, selection, study
from .test_selection import make_synthetic_archive


@pytest.fixture(autouse=True)
def signed_thread_settings(monkeypatch):
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
        monkeypatch.setenv(name, "1")
    with threadpool_limits(limits=1):
        yield


def test_cli_lock_evaluate_and_tabulate_synthetic_bonds(tmp_path, monkeypatch, capsys):
    # Create the same on-disk schema as the financial loader expects, entirely in the pytest directory.
    monkeypatch.setattr(synthetic, "NAMES", synthetic.NAMES + [f"aux_{n}" for n in range(19)])
    ranked, raw = synthetic.frames(engine.LATER, n_bonds=110, n_chars=29, seed=147)
    (tmp_path / "results").mkdir()
    ranked.to_parquet(tmp_path / C.PANEL_RANKED, index=False)
    raw.to_parquet(tmp_path / C.PANEL_UNRANKED, index=False)
    del ranked, raw
    search_panel = data.load_search_panel(tmp_path)
    writable = interface.BondEvaluator(tmp_path / "search", panel=search_panel)
    plan, _ = make_synthetic_archive(tmp_path, evaluator=writable)
    for strategy in ("spread", "tangency"):
        for i in range(10):
            writable(strategy, ref_config(strategy, 5, i / 10))
    frozen = interface.BondEvaluator(tmp_path / "search", panel=search_panel, read_only=True)
    monkeypatch.setattr(cli.table, "VERSION", frozen.version)
    monkeypatch.setattr(C, "ROOT", tmp_path)

    def fixture_table(root):
        assert root == tmp_path
        return frozen

    monkeypatch.setattr(cli.table, "open_table", fixture_table)
    load_panel = engine.load_later_panel
    opened = []

    def fixture_panel(root):
        assert root == tmp_path
        opened.append(root)
        panel = load_panel(root)
        panel.fingerprint["synthetic"] = True
        return panel

    monkeypatch.setattr(engine, "load_later_panel", fixture_panel)
    plan_path, lock_path = tmp_path / "plan.json", tmp_path / "selection.json"
    output = tmp_path / "example_report.json"
    plan_path.write_text(json.dumps(plan))
    cli.main(["lock", "--plan", str(plan_path), "--out", str(lock_path)])
    digest = capsys.readouterr().out.strip().splitlines()[-1]
    assert not opened and len(digest) == 64
    args = ["evaluate", "--lock", str(lock_path), "--sha256", digest, "--out", str(output)]
    with pytest.raises(ValueError, match="SHA-256"):
        cli.main([v if v != digest else "bad-lock" for v in args])
    assert not opened and not output.exists()
    cli.main(args)
    assert opened == [tmp_path]
    report = json.loads(output.read_bytes())
    assert report["data_kind"] == "synthetic" and report["selection_lock_sha256"] == digest
    assert report["actual_bootstrap_draws"] == 10_000 and len(report["references"]) == 4
    primary = [r for r in report["selections"] if r["checkpoint"] == 64]
    assert len(primary) == 8 and len(report["selections"]) == 32
    for strategy in ("spread", "tangency"):
        selection_keys = {r["arm"]: r["key"] for r in primary if r["strategy"] == strategy}
        assert selection_keys["scalar"] == selection_keys["financial"]
        assert report["uncertainty"][strategy]["intervals"]["draws"] == 10_000
        pair = next(c for c in report["uncertainty"][strategy]["contrasts"] if
                    c["checkpoint"] == 64 and c["left_arm"] == "scalar" and c["right_arm"] == "financial")
        assert pair["has_two_complete_series"]
        block = report["uncertainty"][strategy]["intervals"]["blocks"]["6"]
        matched = next(x for x in block["paired"] if x["left"] == pair["left_key"] and x["right"] == pair["right_key"])
        assert matched["difference"]["net_sharpe"]["lower"] == matched["difference"]["net_sharpe"]["upper"] == 0
    for finance in report["configurations"].values():
        assert finance["error"] is None and len(finance["search_rows"]) == 76 and len(finance["rows"]) == 80
        assert finance["rows"][0]["month"] == "2014-01" and finance["rows"][-1]["month"] == "2020-08"
    with pytest.raises(FileExistsError):
        cli.main(args)
    assert opened == [tmp_path]
    capsys.readouterr()
    cli.main(["summary", str(output)])
    rows = list(csv.DictReader(io.StringIO(capsys.readouterr().out)))
    assert len(rows) == 36 and sum(r["checkpoint"] == "64" for r in rows) == 8
    assert all(r["later_net_sharpe"] for r in rows)


def test_rejects_an_unfrozen_numerical_thread_setting(monkeypatch):
    monkeypatch.setenv("VECLIB_MAXIMUM_THREADS", "2")
    with pytest.raises(ValueError, match="before starting Python"):
        cli.check_threads()


def test_changed_archived_search_fails_before_loading_financial_data(tmp_path, monkeypatch):
    plan, scorer = make_synthetic_archive(tmp_path)
    lock_path = tmp_path / "lock.json"
    digest = selection.write_lock(lock_path, selection.build_lock(tmp_path, plan, scorer))
    monkeypatch.setattr(cli.table, "VERSION", scorer.version)
    monkeypatch.setattr(cli.table, "open_table", lambda root: scorer)
    monkeypatch.setattr(engine, "load_later_panel", lambda root: pytest.fail("Opened later data"))
    ledger = tmp_path / plan["blocks"][0]["directory"] / "spread/scalar.json"
    ledger.write_bytes(ledger.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="Search evidence"):
        cli.evaluate_locked(tmp_path, lock_path, digest, tmp_path / "report.json")


def test_all_failures_still_account_for_the_planned_pairs():
    methods = [{"strategy": "spread", "arm": arm, "block": "a", "checkpoint": 64,
                "replicate": 1, "key": None} for arm in ("scalar", "financial")]
    references = [{"strategy": "spread", "arm": "reference_unsmoothed", "key": None}]
    result = study._paired_results(methods, references, {}, "spread", 100)
    assert result["intervals"] is None and len(result["contrasts"]) == 3
    assert all(row["has_two_complete_series"] is False for row in result["contrasts"])
