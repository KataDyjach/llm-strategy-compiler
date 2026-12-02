"""Offline release checks using archived search-period search records and generated monthly observations."""
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest

from llm_pipeline.stage3_search.evaluator.validate_reference import ref_config

spec = importlib.util.spec_from_file_location("six_heldout", Path(__file__).with_name("claude_six_heldout.py"))
six = importlib.util.module_from_spec(spec)
spec.loader.exec_module(six)


class SavedScores:
    read_only = True
    version = six.table.VERSION

    def __init__(self):
        self.values = {}
        for rep in six.EARLY:
            docs, _, _ = six.read_original(six.C.ROOT, rep)
            for s in six.selection.STRATEGIES:
                for a in six.series.ARMS:
                    for row in docs[f"{s}/{a}.json"]["rows"]:
                        if row["config"] is not None:
                            key = (s, json.dumps(row["config"], sort_keys=True))
                            value = row["score_millionths"], row["error"]
                            assert self.values.setdefault(key, value) == value

    def __call__(self, s, cfg):
        return self.values[s, json.dumps(cfg, sort_keys=True)]


def test_search_archive_selection_and_score_tamper():
    surface = SavedScores()
    rows, roles = six.historical_selections(six.C.ROOT, surface)
    assert len(rows) == 24
    assert [roles[str(r)]["original_excluded_from_production"] for r in (1,2,3)] == [False,True,True]
    k = next(iter(surface.values))
    surface.values[k] = (222_222_222, None)
    with pytest.raises(ValueError, match="Historical trial differs"):
        six.historical_selections(six.C.ROOT, surface)


def test_rejects_original_file_changed(tmp_path):
    archive = six.EARLY[1]
    _, digests, _ = six.read_original(six.C.ROOT, 1)
    for name in digests:
        dest = tmp_path / archive / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(six.C.ROOT / archive / name, dest)
    p = tmp_path / archive / "spread/financial.json"
    p.write_bytes(p.read_bytes()+b"\n")
    with pytest.raises(ValueError, match="archive changed"):
        six.read_original(tmp_path,1)


def records(reps):
    return [dict(strategy=s, replicate=r, block=f"rep_{r}", arm=a, checkpoint=64, winner_trial=8,
                 config=ref_config(s, 5, 0.), score_millionths=700000)
            for r in reps for s in six.selection.STRATEGIES for a in six.series.ARMS]


def rows(months):
    return [dict(month=s, gross=.003 + i%7*.0003, trade=.1, trade_scaled=.1, exposure=1.,
                 concentration=.1, n_eligible=10,n_held=10) for i,s in enumerate(months)]


def test_prelock_all_before_first_load_preserve_roles_and_resume(tmp_path, monkeypatch):
    dest=tmp_path/six.OUTPUT
    earlier=records([1,2,3]); newer=records([4,5,6])
    ref=[dict(strategy=s, arm=a, config=ref_config(s,5,0.),score_millionths=700000,error=None)
         for s in six.selection.STRATEGIES for a in six.selection.REFERENCE_ARMS]
    contract=six.study.reporting_contract()
    snapshot=dict(historical_trial_64_selections=earlier, historical_roles={str(r):{"original_role":
                  "internal pilot" if r==1 else "separate-pilot"} for r in [1,2,3]},
                  references=ref, prospective_lock_sha256="d"*64, prepared_search_inputs={"p":"ok"})
    monkeypatch.setattr(six,"build",lambda root:(dict(snapshot),dict(selections=newer)))
    monkeypatch.setattr(six.cli,"check_threads",lambda:None)
    monkeypatch.setattr(six,"read_original",lambda *args:None)
    opened=[]
    def assert_selected(root):
        assert root==tmp_path
        pin=six.recovery.read(dest/"all_six_selection_receipt.json")
        assert pin["sha256"] == six.C.sha256_file(dest/"all_six_selection_lock.json")
        assert len(six.recovery.read(dest/"all_six_selection_lock.json")["historical_trial_64_selections"])==24
    def mock_report(items, references):
        configurations={}; annotated=[]
        for x in items+references:
            k=six.catalogue.key(x["strategy"],x["config"])
            if k not in configurations:
                later=rows(six.primary.reporting.MONTHS); search=rows(six.primary.reporting.SEARCH_MONTHS)
                configurations[k]=dict(configuration=x["config"],strategy=x["strategy"],rows=later,
                                      search_rows=search,search_score_millionths=700000,error=None,
                                      later_summary=six.primary.reporting.summarize(later),
                                      search_summary=six.primary.reporting.summarize(search,period="search"))
            annotated.append({**x,"key":k,"error":None})
        return dict(configurations=configurations,selections=annotated[:len(items)],references=annotated[len(items):],
                    reporting_contract=contract,actual_bootstrap_draws=six.study.BOOTSTRAP_DRAWS,
                    selection_evaluator_version=six.table.VERSION,data_kind="locked historical evaluation")
    def fake_primary(root):
        assert_selected(root)
        path=root/six.primary.OUTPUT/"heldout_report.json"
        if not path.exists():
            opened.append("prospective")
            six.cli.write_report(path,mock_report(newer,ref))
            six.recovery.record(root/six.series.SERIES/"heldout_report_receipt.json",
                {"selection_lock_sha256":"d"*64,"report_sha256":six.C.sha256_file(path)})
    def fake_loader(root):
        assert_selected(root); opened.append("historic"); return SimpleNamespace(fingerprint={"p":"ok"})
    monkeypatch.setattr(six.primary,"release",fake_primary)
    monkeypatch.setattr(six.engine,"load_later_panel",fake_loader)
    monkeypatch.setattr(six.study,"evaluate_selections",lambda panel,lock:mock_report(lock["selections"],lock["references"]))
    with six.followon.repetition_lock(dest), pytest.raises(RuntimeError,match="Another writer"):
        six.release(tmp_path)
    summary=six.release(tmp_path)
    assert [r["replicate"] for r in six.recovery.read(summary)["trial_64_results"]] == [i for i in range(1,7) for _ in range(8)]
    assert len(set(r["analysis_role"] for r in six.recovery.read(summary)["trial_64_results"]))==3
    assert six.release(tmp_path)==summary
    assert opened==["prospective","historic"]
    path=dest/"rep_003_descriptive.json"
    path.write_bytes(path.read_bytes()+b"\n")
    with pytest.raises(RuntimeError,match="Existing recovery record differs"):
        six.release(tmp_path)
    assert opened==["prospective","historic"]
