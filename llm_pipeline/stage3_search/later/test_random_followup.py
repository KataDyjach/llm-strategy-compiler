"""The only real artifacts this test reads are pre-2014 search outcomes and their metadata."""
import importlib.util
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest

spec = importlib.util.spec_from_file_location("random_followup", Path(__file__).with_name("random_followup.py"))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))


@pytest.fixture(autouse=True)
def block_actual_io(monkeypatch):
    for obj, fn in ((mod.engine, "load_later_panel"), (mod.table, "open_table")):
        monkeypatch.setattr(obj, fn, lambda *args: pytest.fail("Unexpected financial input access"))


@pytest.fixture
def snap(tmp_path):
    real = mod.C.ROOT
    raw = (real / mod.SNAPSHOT).read_bytes()
    path = tmp_path / mod.SNAPSHOT
    path.parent.mkdir(parents=True)
    path.write_bytes(raw)
    for name in json.loads(raw)["source_sha256"]:
        dest = tmp_path / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(real / name, dest)
    return mod.read_snapshot(tmp_path)


class Replay:
    read_only, version = True, mod.table.VERSION
    panel = SimpleNamespace(fingerprint={"ranked_sha256": "sim-a", "unranked_sha256": "sim-b"})

    def __init__(self, root):
        self.scores = {}
        for strategy in mod.selection.STRATEGIES:
            for arm in mod.ARMS:
                source = mod.EXTENSION if arm == "financial" else mod.ORIGINAL
                path = root / source / strategy / f"{arm}.json"
                for row in json.loads(path.read_bytes())["rows"]:
                    key = mod.catalogue.key(strategy, row["config"])
                    self.scores[key] = (row["score_millionths"], None)

    def __call__(self, strategy, config):
        return self.scores[mod.catalogue.key(strategy, config)]


def test_requires_completed_first_release(tmp_path):
    with pytest.raises(ValueError, match="must be published first"):
        mod.release(tmp_path)
    assert not (tmp_path / mod.OUTPUT.parent).exists()


def test_verifies_first_release_receipts(tmp_path, monkeypatch):
    batch = tmp_path / mod.claude_three_runs.SERIES
    first = tmp_path / mod.FIRST / "heldout_report.json"
    write(first, {"fixture": True})
    receipt = {"report_sha256": mod.C.sha256_file(first), "selection_lock_sha256": "dummy-pin"}
    write(batch / "heldout_report_receipt.json", receipt)
    write(batch / "heldout_selection_receipt.json", {"selection_lock_sha256": "dummy-pin"})
    def read_lock(path, stamp):
        assert path == tmp_path / mod.FIRST / "selection_lock.json" and stamp == "dummy-pin"
        return dict(references=["ref"], plan=mod.claude_three_runs.cohort(), evaluator_version=mod.table.VERSION)
    monkeypatch.setattr(mod.selection, "read_lock", read_lock)
    assert mod.first_release(tmp_path) == (["ref"], receipt)
    write(first, {"fixture": "edited"})
    with pytest.raises(ValueError, match="checksum"):
        mod.first_release(tmp_path)
    write(batch / "heldout_selection_receipt.json", {"selection_lock_sha256": "other"})
    with pytest.raises(ValueError, match="receipts disagree"):
        mod.first_release(tmp_path)


def test_checks_all_ledgers_and_first_winner_trials(tmp_path, snap):
    search = Replay(tmp_path)
    rows = mod.selected_rows(tmp_path, snap, search, [])
    assert len(rows) == 8 and len(search.scores) == 391
    assert [r["winner_trial"] for r in rows] == [24, 63, 64, 40, 5, 33, 16, 17]
    assert len({mod.catalogue.key(r["strategy"], r["config"]) for r in rows}) == 7
    assert rows[-1]["config"] == rows[-2]["config"]
    search.scores[next(iter(search.scores))] = (999, None)
    with pytest.raises(ValueError, match="released search score"):
        mod.selected_rows(tmp_path, snap, search, [])


def test_snapshot_and_source_changes_stop_before_panel(tmp_path, snap, monkeypatch):
    monkeypatch.setattr(mod, "first_release", lambda root: ([], {}))
    (tmp_path / mod.ORIGINAL / "spread/result.json").write_text("{}")
    with pytest.raises(ValueError, match="Changed search evidence"):
        mod.release(tmp_path)
    (tmp_path / mod.SNAPSHOT).write_text("{}")
    with pytest.raises(ValueError, match="snapshot checksum"):
        mod.release(tmp_path)


def test_report_separate_labeled_and_cannot_be_rerun(tmp_path, snap, monkeypatch):
    search = Replay(tmp_path)
    refs = []
    for s in mod.selection.STRATEGIES:
        cfg = next(r["configuration"] for r in snap["selections"] if r["portfolio"] == s)
        for a in mod.selection.REFERENCE_ARMS:
            refs.append(dict(strategy=s, arm=a, config=cfg, score_millionths=search(s, cfg)[0], error=None))
    monkeypatch.setattr(mod, "first_release", lambda root: (refs, {"report_sha256": "test-receipt"}))
    monkeypatch.setattr(mod.cli, "check_threads", lambda: None)
    monkeypatch.setattr(mod.table, "open_table", lambda root: search)
    search_calls = []
    monkeypatch.setattr(mod.engine, "load_later_panel", lambda root: search_calls.append(root) or search.panel)
    def stub_study(panel, lock):
        assert len(lock["selections"]) == 8 and all(r["checkpoint"] == 64 for r in lock["selections"])
        assert lock["references"] == refs and lock["evaluator_version"] == search.version
        return dict(data_kind="locked historical evaluation", selections=lock["selections"])
    monkeypatch.setattr(mod.study, "evaluate_selections", stub_study)
    dest = mod.release(tmp_path)
    report = json.loads(dest.read_bytes())
    assert report["source_designations"]["original_excluded_from_production"] is True
    assert report["excluded_from_production"] is True
    assert report["first_release_receipt"]["report_sha256"] == "test-receipt"
    assert report["search_snapshot_sha256"] == mod.SNAPSHOT_SHA256
    with pytest.raises(FileExistsError):
        mod.release(tmp_path)
    assert search_calls == [tmp_path] and dest == tmp_path / mod.OUTPUT


def test_changed_evaluator_outcome_prevents_panel_access(tmp_path, snap, monkeypatch):
    search = Replay(tmp_path)
    search.scores[next(iter(search.scores))] = (None, "FIT_FAILED")
    monkeypatch.setattr(mod, "first_release", lambda root: ([], {}))
    monkeypatch.setattr(mod.cli, "check_threads", lambda: None)
    monkeypatch.setattr(mod.table, "open_table", lambda root: search)
    with pytest.raises(ValueError, match="released search score"):
        mod.release(tmp_path)
    assert not (tmp_path / mod.OUTPUT).exists()
