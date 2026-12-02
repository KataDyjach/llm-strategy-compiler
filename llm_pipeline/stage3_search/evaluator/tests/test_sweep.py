"""The resumable score table: small sweep, interruption, restart, lookups, cold recomputation, incidents, side-by-side
writers (assignment of 26 November, item 4; protocol page 17). Synthetic data only."""
import json
import threading

import pytest

from llm_pipeline.stage3_search.evaluator import catalogue, config as C, interface, model, portfolio as P, sweep, synthetic

CAL = synthetic.SMALL
interface_real = interface.BondEvaluator
PATHS = [model.ModelPath(1, "duration_spread", "cross_sectional_rank", "expanding", "restricted"),
         model.ModelPath(2, "none", "clipped_z_score", "rolling_60", "unrestricted"),
         model.ModelPath(8, "historical_volatility", "cross_sectional_rank", "expanding", "unrestricted")]   # 8 factors + alpha: cannot be fitted here
KEYS = {p.key for p in PATHS}
SMALL_CATALOGUE = {s: [c for c in catalogue.enumerate_configs(s) if model.ModelPath.of(c).key in KEYS] for s in ("spread", "tangency")}
N = {s: len(v) for s, v in SMALL_CATALOGUE.items()}                     # spread 3 x 540, tangency 60 + 120 + 120


@pytest.fixture()
def small(monkeypatch):
    """A three-path catalogue, so that a whole table fits in a test."""
    monkeypatch.setattr(model, "all_paths", lambda: list(PATHS))
    monkeypatch.setattr(catalogue, "enumerate_configs", lambda strategy: iter(SMALL_CATALOGUE[strategy]))


@pytest.fixture(scope="module")
def pan():
    return synthetic.panel(CAL, n_chars=7, alpha_scale=0.05)            # 8 instruments


def make(tmp_path, pan, name="cache"):
    return interface.BondEvaluator(tmp_path / name, panel=pan, calendar=CAL)


def lines_of(tmp_path, name="cache"):
    return sorted(l for f in (tmp_path / name / "results").rglob("*.jsonl") for l in f.read_text().splitlines())


def public(tmp_path, name="cache"):
    out = {}
    for l in lines_of(tmp_path, name):
        try:
            r = json.loads(l)
        except ValueError:                                              # a record cut short: not a result
            continue
        out[r["key"]] = (r["score_millionths"], r["error"])
    return out


def test_counts_of_the_test_catalogue():
    assert N == {"spread": 1620, "tangency": 300}


def test_interrupted_sweep_restarts_looks_up_and_completes(tmp_path, pan, small):
    cache = tmp_path / "cache"
    log = []
    ev = make(tmp_path, pan)
    real = ev.evaluate
    def stopping(strategy, cfg):                                        # the stop file appears while the sweep runs
        if ev.stats["fresh"] == 700:
            (cache / "sweep").mkdir(exist_ok=True); (cache / "sweep" / "STOP_first").write_text("")
        return real(strategy, cfg)
    ev.evaluate = stopping
    a = sweep.run(cache, "first", evaluator=ev, log=log.append)
    assert a["stopped"] and 700 <= a["settings_done"] < 760 and a["lookups"] == 0 and a["paths_done"] == 1
    rep = sweep.report(cache, evaluator=make(tmp_path, pan))
    assert not rep["table_complete"] and rep["portfolios"]["spread"]["not_computed"] + rep["portfolios"]["tangency"]["not_computed"] == 1920 - a["settings_done"]
    with pytest.raises(SystemExit):                                     # the same job name cannot be started again
        sweep.run(cache, "first", evaluator=make(tmp_path, pan), log=log.append)
    b = sweep.run(cache, "second", evaluator=make(tmp_path, pan), log=log.append)      # restart: a new object, the same cache
    assert not b["stopped"] and b["settings_done"] == 1920 and b["lookups"] == a["settings_done"] and b["fresh"] == 1920 - a["settings_done"]
    assert b["paths_done"] == 3 and b["bytes_written"] > 0 and b["wall_seconds"] > 0 and b["peak_rss_mb"] > 0
    rep = sweep.report(cache, evaluator=make(tmp_path, pan))
    sp, tg = rep["portfolios"]["spread"], rep["portfolios"]["tangency"]
    assert rep["table_complete"] and sp["complete"] and tg["complete"]
    assert sp["finite_scores"] == 1080 and sp["reproducible_failures"] == {"FIT_FAILED": 540} and sp["not_computed"] == 0
    assert tg["finite_scores"] == 180 and tg["reproducible_failures"] == {"FIT_FAILED": 120} and tg["duplicate_lines"] == 0
    assert len(lines_of(tmp_path)) == 1920 == len(public(tmp_path))     # each canonical key accounted for exactly once
    c = sweep.run(cache, "third", evaluator=make(tmp_path, pan), log=log.append)       # a repeat: lookups only
    assert c["fresh"] == 0 and c["lookups"] == 1920 and c["fits_computed"] == 0 and len(lines_of(tmp_path)) == 1920
    v = sweep.verify(cache, n_paths=3, per_path=5, seed=4, evaluator=make(tmp_path, pan))     # cold, from nothing
    assert v["all_equal"] and v["settings_checked"] == 30 and v["public_results_equal"] == 30 and v["raw_values_within_tolerance"] == 30
    assert v["missing_or_invalid_in_table"] == 0 and v["fits_recomputed"] > 0
    text = "\n".join(log)                                               # progress carries counts, never a score
    assert "score" not in text and "millionths" not in text and '"event": "path"' in text and "eta_s" in text


def test_uninterrupted_sweep_gives_the_same_table(tmp_path, pan, small):
    ev = make(tmp_path, pan, "x")
    real = ev.evaluate
    def stopping(strategy, cfg):
        if ev.stats["fresh"] == 333:
            (tmp_path / "x" / "sweep").mkdir(exist_ok=True); (tmp_path / "x" / "sweep" / "STOP_a").write_text("")
        return real(strategy, cfg)
    ev.evaluate = stopping
    sweep.run(tmp_path / "x", "a", evaluator=ev, log=lambda s: None)
    sweep.run(tmp_path / "x", "b", evaluator=make(tmp_path, pan, "x"), log=lambda s: None)
    sweep.run(tmp_path / "y", "one", evaluator=make(tmp_path, pan, "y"), log=lambda s: None)
    # exact: key membership, six-decimal score, error code, configuration, version
    assert public(tmp_path, "x") == public(tmp_path, "y") and len(public(tmp_path, "x")) == 1920
    rx, ry = ({r["key"]: r for r in map(json.loads, lines_of(tmp_path, n))} for n in ("x", "y"))
    assert rx.keys() == ry.keys() and all((rx[k]["config"], rx[k]["version"], rx[k]["strategy"]) == (ry[k]["config"], ry[k]["version"], ry[k]["strategy"]) for k in rx)
    # private numbers (unrounded score, monthly series): within the documented tolerance. Two computations of one
    # setting can differ by up to 1.78e-15 (results/stage3/evaluator_review_mac_2026-11-26/restart_test.log).
    assert C.PRIVATE_SERIES_TOL == 1e-9 and all(sweep.raw_agreement(rx[k], ry[k]) for k in rx)
    worst = max(abs(float(rx[k]["score_repr"]) - float(ry[k]["score_repr"])) for k in rx if rx[k]["error"] is None)
    assert worst <= 1e-12                                               # far inside the tolerance; the sandbox gives 0.0


def test_technical_error_is_counted_left_unstored_and_retried(tmp_path, pan, small, monkeypatch):
    cache = tmp_path / "cache"
    real = P.account
    state = {"n": 0}
    def flaky(*a, **k):
        state["n"] += 1
        if state["n"] in (40, 41):
            raise OSError("disk full")
        return real(*a, **k)
    monkeypatch.setattr(P, "account", flaky)
    a = sweep.run(cache, "a", evaluator=make(tmp_path, pan), log=lambda s: None)
    assert a["technical_incidents"] == 2 and a["settings_done"] == 1918 and not a["stopped"]
    rep = sweep.report(cache, evaluator=make(tmp_path, pan))
    sp = rep["portfolios"]["spread"]
    assert sp["outstanding_technical_incidents"] == 2 and sp["not_computed"] == 2 and not rep["table_complete"]
    monkeypatch.setattr(P, "account", real)
    b = sweep.run(cache, "b", evaluator=make(tmp_path, pan), log=lambda s: None)
    assert b["fresh"] == 2 and b["lookups"] == 1918 and b["technical_incidents"] == 0
    rep = sweep.report(cache, evaluator=make(tmp_path, pan))
    assert rep["table_complete"] and rep["portfolios"]["spread"]["outstanding_technical_incidents"] == 0


def test_a_record_cut_short_by_a_crash_is_ignored_and_computed_again(tmp_path, pan, small):
    cache = tmp_path / "cache"
    sweep.run(cache, "a", evaluator=make(tmp_path, pan), log=lambda s: None, max_settings=30)
    f = next((cache / "results").rglob("*.jsonl"))
    whole = f.read_bytes()
    f.write_bytes(whole[: len(whole) - 200])                            # the last record loses its end and its newline
    ev = make(tmp_path, pan)
    b = sweep.run(cache, "b", evaluator=ev, log=lambda s: None, max_settings=30)
    assert ev.stats["damaged_lines"] == 1 and b["fresh"] == 1 and b["lookups"] == 29
    rep = sweep.report(cache, evaluator=make(tmp_path, pan))
    assert rep["portfolios"]["spread"]["damaged_lines"] == 1 and rep["portfolios"]["spread"]["conflicting_records"] == 0
    assert rep["portfolios"]["spread"]["finite_scores"] == 30


def test_side_by_side_writers_are_safe(tmp_path, pan, small):
    """Three writers at once on one cache: two on the same shard (they compete for the same model paths) and one on
    another shard. The table equals the one a single writer produces, with every key stored exactly once."""
    cache = tmp_path / "par"
    out, errors = {}, []
    def work(name, shard):
        try:
            out[name] = sweep.run(cache, name, shard=shard, evaluator=make(tmp_path, pan, "par"), log=lambda s: None)
        except Exception as e:                                          # pragma: no cover
            import traceback; errors.append(traceback.format_exc())
    threads = [threading.Thread(target=work, args=a) for a in (("w1", (0, 2)), ("w2", (0, 2)), ("w3", (1, 2)))]
    [t.start() for t in threads]; [t.join() for t in threads]
    assert not errors
    left = sweep.run(cache, "rest", evaluator=make(tmp_path, pan, "par"), log=lambda s: None)       # picks up any path that was busy
    sweep.run(tmp_path / "ser", "one", evaluator=make(tmp_path, pan, "ser"), log=lambda s: None)
    assert public(tmp_path, "par") == public(tmp_path, "ser") and len(lines_of(tmp_path, "par")) == 1920
    rep = sweep.report(cache, evaluator=make(tmp_path, pan, "par"))
    assert rep["table_complete"] and all(p["duplicate_lines"] == 0 and p["damaged_lines"] == 0 for p in rep["portfolios"].values())
    assert out["w1"]["paths_busy"] + out["w2"]["paths_busy"] >= 1 or out["w1"]["lookups"] + out["w2"]["lookups"] > 0
    assert left["technical_incidents"] == 0


# ============================================================================ records written under another key
def _first_two(tmp_path, pan, name="k"):
    ev = make(tmp_path, pan, name)
    a, b = SMALL_CATALOGUE["spread"][0], SMALL_CATALOGUE["spread"][1]
    ra, rb = ev("spread", a), ev("spread", b)
    assert ra != rb
    f = ev._result_file("spread", model.ModelPath.of(a))
    return ev, a, b, ra, rb, f


def test_a_record_filed_under_another_key_is_never_served(tmp_path, pan, small):
    """The four-key case: B's configuration and result written under A's key."""
    ev, a, b, ra, rb, f = _first_two(tmp_path, pan)
    first, second = map(json.loads, f.read_text().splitlines())
    wrong = dict(second, key=first["key"]); wrong["sha256"] = interface.record_digest(wrong)      # even with a fresh fingerprint
    f.write_text(json.dumps(wrong) + "\n" + json.dumps(second) + "\n")
    got = interface.read_result_file(f, "spread", f.stem, ev.version)
    assert list(got["records"]) == [second["key"]] and got["rejected"] == [{"line": 1, "why": "key does not belong to the stored configuration"}]
    rep = sweep.report(tmp_path / "k", evaluator=make(tmp_path, pan, "k"))
    assert not rep["coverage_complete"] and rep["portfolios"]["spread"]["rejected_records"] == 1 and rep["portfolios"]["spread"]["finite_scores"] == 1
    ver = sweep.verify(tmp_path / "k", n_paths=3, per_path=1000, seed=1, evaluator=make(tmp_path, pan, "k"))
    assert not ver["all_equal"] and ver["missing_or_invalid_in_table"] >= 1          # A has no valid record: verification fails
    fresh = make(tmp_path, pan, "k")
    assert fresh("spread", a) == ra and fresh.stats["rejected_records"] == 1 and fresh.stats["fresh"] == 1   # A is computed again, not looked up


@pytest.mark.parametrize("change,why", [
    (lambda r: r.update(version="stage3-bond-evaluator/other"), "evaluator version"),
    (lambda r: r.update(strategy="tangency"), "strategy"),
    (lambda r: r.update(score_millionths=r["score_millionths"] + 1), "score does not match its stored unrounded value"),
    (lambda r: r["config"].update(smoothing=0.5), "key does not belong to the stored configuration"),
    (lambda r: r["config"].update(factors=2), "key does not belong to the stored configuration"),
    (lambda r: r.update(error="SOMETHING_ELSE", score_millionths=None), "result is neither a score nor a fixed error code"),
    (lambda r: r.pop("config"), "malformed record"),
    (lambda r: r["private"]["series"].update(gross=[g + 0.01 for g in r["private"]["series"]["gross"]]), "monthly series do not reproduce the score"),
    (lambda r: r["private"].update(sharpe_gross=123.0), "record fingerprint"),
    (lambda r: r["private"]["events"].update(pinv=3), "record fingerprint"),
    (lambda r: r.pop("sha256"), "record fingerprint"),
])
def test_every_part_of_the_binding_is_checked(tmp_path, pan, small, change, why):
    ev, a, b, ra, rb, f = _first_two(tmp_path, pan)
    rec = json.loads(f.read_text().splitlines()[0])
    assert interface.binding_problem(rec, "spread", f.stem, ev.version) is None
    change(rec)
    if why not in ("record fingerprint", "malformed record"):             # the edit is caught even if the fingerprint is recomputed
        rec["sha256"] = interface.record_digest(rec)
    assert interface.binding_problem(rec, "spread", f.stem, ev.version) == why
    assert interface.binding_problem(json.loads(f.read_text().splitlines()[0]), "spread", "k2__none__clipped_z_score__rolling_60__unrestricted", ev.version) == "model path"


def test_release_check_needs_coverage_clean_files_and_agreement(tmp_path, pan, small, monkeypatch):
    cache = tmp_path / "rel"
    sweep.run(cache, "a", evaluator=make(tmp_path, pan, "rel"), log=lambda s: None)
    ok = sweep.release(cache, n_paths=3, per_path=4, seed=2, evaluator=make(tmp_path, pan, "rel"))
    assert ok["accepted"] and ok["coverage_complete"] and ok["files_clean"] and ok["verification_agrees"]
    f = next((cache / "results").rglob("spread/*.jsonl"))
    whole = f.read_text()
    f.write_text(whole + whole.splitlines()[0] + "\n")                    # an identical duplicate line
    dup = sweep.release(cache, n_paths=3, per_path=4, seed=2, evaluator=make(tmp_path, pan, "rel"))
    assert dup["coverage_complete"] and not dup["files_clean"] and not dup["accepted"] and dup["coverage"]["spread"]["duplicate_lines"] == 1
    f.write_text(whole + '{"key": "spread|fact')                           # a crash fragment at the end
    torn = sweep.release(cache, n_paths=3, per_path=4, seed=2, evaluator=make(tmp_path, pan, "rel"))     # no JSONDecodeError anywhere
    assert torn["coverage_complete"] and not torn["accepted"] and torn["coverage"]["spread"]["damaged_lines"] == 1 and torn["verification_agrees"]
    lines = whole.splitlines()
    f.write_text("\n".join(lines[:-3]) + "\n")                           # three settings missing
    short = sweep.release(cache, n_paths=3, per_path=4, seed=2, evaluator=make(tmp_path, pan, "rel"))
    assert not short["coverage_complete"] and not short["accepted"] and short["coverage"]["spread"]["not_computed"] == 3
    f.write_text(whole + whole.splitlines()[0] + "\n" + '{"torn')
    done = sweep.repair(cache, evaluator=make(tmp_path, pan, "rel"))
    assert done == {"files_rewritten": 1, "lines_dropped": 2} and len(list(f.parent.glob(f.name + ".before_repair.*"))) == 1
    again = sweep.release(cache, n_paths=3, per_path=4, seed=2, evaluator=make(tmp_path, pan, "rel"))
    assert again["accepted"] and f.read_text() == "".join(json.dumps(json.loads(l), sort_keys=True) + "\n" for l in lines)
    # the exit status of the command follows the check
    for accepted, code in ((True, 0), (False, 1)):
        monkeypatch.setattr(sweep, "release", lambda *a, **k: {"accepted": accepted})
        with pytest.raises(SystemExit) as e:
            sweep.main(["release", str(cache)])
        assert e.value.code == code


@pytest.mark.parametrize("mode", ["error", "short"])
def test_a_failed_write_is_an_incident_and_the_key_stays_open(tmp_path, pan, small, monkeypatch, mode):
    cache = tmp_path / "w"
    real = interface.os.write
    state = {"n": 0}
    def failing(fd, data):
        state["n"] += 1
        if state["n"] == 25:
            if mode == "error":
                raise OSError(28, "No space left on device")
            return real(fd, data[: len(data) // 2])                        # half a record reaches the file
        return real(fd, data)
    monkeypatch.setattr(interface.os, "write", failing)
    ev = make(tmp_path, pan, "w")
    a = sweep.run(cache, "a", evaluator=ev, log=lambda s: None, max_settings=60)
    monkeypatch.setattr(interface.os, "write", real)
    assert a["technical_incidents"] == 1 and a["settings_done"] == 60 and ev.stats["fresh"] == 60
    journal = [json.loads(l) for l in (cache / "incidents.jsonl").read_text().splitlines()]
    assert len(journal) == 1 and journal[0]["type"] == "DurabilityError"
    rep = sweep.report(cache, evaluator=make(tmp_path, pan, "w"))
    sp = rep["portfolios"]["spread"]
    assert sp["finite_scores"] == 60 and sp["outstanding_technical_incidents"] == 1 and not sp["files_clean"]
    # the same run went on writing to that file: before its next record it retried the flush, which then worked
    assert ev.stats["durability_retries"] == 1 and sp["files_with_unconfirmed_writes"] == 0
    assert len(list((cache / "results").rglob("*.unconfirmed.resolved.*"))) == 1
    assert sp["damaged_lines"] == (1 if mode == "short" else 0) and journal[0]["key"] not in public(tmp_path, "w")
    b = sweep.run(cache, "b", evaluator=make(tmp_path, pan, "w"), log=lambda s: None, max_settings=61)
    assert b["fresh"] == 1 and b["lookups"] == 60 and b["technical_incidents"] == 0
    rep = sweep.report(cache, evaluator=make(tmp_path, pan, "w"))
    assert rep["portfolios"]["spread"]["outstanding_technical_incidents"] == 0 and journal[0]["key"] in public(tmp_path, "w")
    assert rep["portfolios"]["spread"]["files_with_unconfirmed_writes"] == 0
    assert rep["portfolios"]["spread"]["files_clean"] == (mode == "error")  # the half record stays until repair


def test_stop_request_is_seen_before_the_next_setting(tmp_path, pan, small):
    cache = tmp_path / "s"
    ev = make(tmp_path, pan, "s")
    real = ev.evaluate
    def stopping(strategy, cfg):
        out = real(strategy, cfg)
        if ev.stats["fresh"] == 7:
            (cache / "sweep" / "STOP_j").write_text("")
        return out
    ev.evaluate = stopping
    c = sweep.run(cache, "j", evaluator=ev, log=lambda s: None)
    assert c["stopped"] and c["settings_done"] == 7


def test_missing_file_locks_stop_the_run_unless_one_writer_is_promised(tmp_path, pan, small, monkeypatch):
    def no_locks(*a, **k):
        raise OSError(95, "Operation not supported")
    monkeypatch.setattr(sweep.fcntl, "flock", no_locks)
    with pytest.raises(SystemExit, match="single-writer"):
        sweep.run(tmp_path / "l", "a", evaluator=make(tmp_path, pan, "l"), log=lambda s: None, max_settings=5)
    ev = interface.BondEvaluator(tmp_path / "l", panel=pan, calendar=CAL, locking=False)
    c = sweep.run(tmp_path / "l", "b", evaluator=ev, log=lambda s: None, max_settings=5, single_writer=True)
    assert c["settings_done"] == 5 and c["technical_incidents"] == 0


def test_private_part_exchanged_under_a_correct_key_and_score_is_rejected(tmp_path, pan, small):
    """Record A keeps its key, configuration and score but carries B's monthly series."""
    ev, a, b, ra, rb, f = _first_two(tmp_path, pan)
    first, second = map(json.loads, f.read_text().splitlines())
    swapped = dict(first, private=second["private"])
    for refingerprinted in (False, True):
        if refingerprinted:
            swapped["sha256"] = interface.record_digest(swapped)
        f.write_text(json.dumps(swapped) + "\n" + json.dumps(second) + "\n")
        got = interface.read_result_file(f, "spread", f.stem, ev.version)
        assert list(got["records"]) == [second["key"]] and len(got["rejected"]) == 1
        assert got["rejected"][0]["why"] == "monthly series do not reproduce the score"       # with or without a fresh fingerprint
    rep = sweep.report(tmp_path / "k", evaluator=make(tmp_path, pan, "k"))
    assert rep["portfolios"]["spread"]["rejected_records"] == 1 and rep["portfolios"]["spread"]["finite_scores"] == 1


def test_command_exit_status_for_run_and_release(tmp_path, pan, small, monkeypatch):
    """Through the command entry point itself, with the evaluator built on the synthetic panel."""
    cache = tmp_path / "cli"
    monkeypatch.setattr(sweep.interface, "BondEvaluator", lambda cache_dir, **kw: interface_real(cache_dir, **{"panel": pan, "calendar": CAL, **kw}))
    real_account, state = P.account, {"n": 0}
    def flaky(*a, **k):
        state["n"] += 1
        if state["n"] == 10:
            raise OSError("disk full")
        return real_account(*a, **k)
    monkeypatch.setattr(P, "account", flaky)
    with pytest.raises(SystemExit) as e:                                  # a run with a technical incident: status 1
        sweep.main(["run", str(cache), "--job", "a"])
    assert e.value.code == 1
    with pytest.raises(SystemExit) as e:                                  # an incomplete table: release status 1
        sweep.main(["release", str(cache), "--paths", "3", "--per-path", "2"])
    assert e.value.code == 1
    monkeypatch.setattr(P, "account", real_account)
    with pytest.raises(SystemExit) as e:                                  # the rerun fills the open key: status 0
        sweep.main(["run", str(cache), "--job", "b"])
    assert e.value.code == 0
    with pytest.raises(SystemExit) as e:                                  # complete, clean, sample agrees: release status 0
        sweep.main(["release", str(cache), "--paths", "3", "--per-path", "2"])
    assert e.value.code == 0
    f = next((cache / "results").rglob("spread/*.jsonl"))
    f.write_text(f.read_text() + f.read_text().splitlines()[0] + "\n")
    with pytest.raises(SystemExit) as e:                                  # a duplicate line: release status 1
        sweep.main(["release", str(cache), "--paths", "3", "--per-path", "2"])
    assert e.value.code == 1


def test_a_torn_incident_line_does_not_swallow_the_next_incident(tmp_path, pan, small, monkeypatch):
    cache = tmp_path / "inc"
    ev = make(tmp_path, pan, "inc")
    (cache / "incidents.jsonl").write_text('{"time": "x", "key": "spread|cut')          # an entry cut short, no newline
    monkeypatch.setattr(P, "account", lambda *a, **k: (_ for _ in ()).throw(OSError("disk")))
    with pytest.raises(OSError):
        ev("spread", SMALL_CATALOGUE["spread"][0])
    monkeypatch.undo()
    lines = (cache / "incidents.jsonl").read_text().splitlines()
    assert len(lines) == 2 and json.loads(lines[1])["type"] == "OSError"
    rep = sweep.report(cache, evaluator=make(tmp_path, pan, "inc"))
    assert rep["portfolios"]["spread"]["outstanding_technical_incidents"] == 1


def test_read_only_object_does_not_write_through_any_door(tmp_path, pan, small):
    w = make(tmp_path, pan, "ro")
    cfg = SMALL_CATALOGUE["spread"][0]
    w("spread", cfg)
    snapshot = lambda: sorted((str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in (tmp_path / "ro").rglob("*") if p.is_file())
    before = snapshot()
    r = interface.BondEvaluator(tmp_path / "ro", panel=pan, calendar=CAL, read_only=True)
    r.series("spread", cfg); r.fits(model.ModelPath.of(cfg)); r("spread", cfg)
    assert snapshot() == before
    other = SMALL_CATALOGUE["spread"][600]                                # a setting on a model path that was never fitted
    for call in (lambda: r("spread", other), lambda: r.series("spread", other), lambda: r.fits(model.ModelPath.of(other))):
        with pytest.raises(interface.FrozenTableMiss):
            call()
    assert snapshot() == before


# ============================================================================ checks of release 0.3.0
def test_a_failed_flush_after_a_complete_write_is_retried_before_the_record_is_believed(tmp_path, pan, small, monkeypatch):
    cache = tmp_path / "fs"
    cfg = SMALL_CATALOGUE["spread"][0]
    ev = make(tmp_path, pan, "fs")
    real = interface.os.fsync
    def broken(fd):
        raise OSError(5, "I/O error while flushing")
    monkeypatch.setattr(interface.os, "fsync", broken)
    with pytest.raises(interface.DurabilityError):
        ev("spread", cfg)
    f = ev._result_file("spread", model.ModelPath.of(cfg))
    assert len(f.read_text().splitlines()) == 1 and interface.unconfirmed_marker(f).exists()     # the whole record is there, unconfirmed
    rep = sweep.report(cache, evaluator=make(tmp_path, pan, "fs"))["portfolios"]["spread"]
    assert rep["files_with_unconfirmed_writes"] == 1 and rep["files_failing_flush_check"] == 1 and not rep["files_clean"]   # the disk is still failing
    again = make(tmp_path, pan, "fs")                                     # the disk still fails: the record is not served
    with pytest.raises(interface.DurabilityError):
        again("spread", cfg)
    ro = interface.BondEvaluator(cache, panel=pan, calendar=CAL, read_only=True)
    with pytest.raises(interface.DurabilityError):
        ro("spread", cfg)
    monkeypatch.setattr(interface.os, "fsync", real)                      # the disk works again
    with pytest.raises(interface.DurabilityError):                        # a read-only object cannot make the write good
        interface.BondEvaluator(cache, panel=pan, calendar=CAL, read_only=True)("spread", cfg)
    flushed = []
    monkeypatch.setattr(interface.os, "fsync", lambda fd: (flushed.append(fd), real(fd))[1])
    good = make(tmp_path, pan, "fs")
    out = good("spread", cfg)
    assert out[1] is None and flushed and good.stats["durability_retries"] == 1 and good.stats["cache_hits"] == 1 and good.stats["fresh"] == 0
    assert not interface.unconfirmed_marker(f).exists() and len(list(f.parent.glob(f.name + ".unconfirmed.resolved.*"))) == 1
    monkeypatch.setattr(interface.os, "fsync", real)
    sweep.run(cache, "rest", evaluator=make(tmp_path, pan, "fs"), log=lambda s: None)
    rel = sweep.release(cache, n_paths=3, per_path=3, seed=5, evaluator=make(tmp_path, pan, "fs"))
    assert rel["accepted"] and rel["coverage"]["spread"]["files_with_unconfirmed_writes"] == 0


def test_a_complete_record_written_without_its_newline_is_not_accepted_until_made_good(tmp_path, pan, small, monkeypatch):
    cache = tmp_path / "nl"
    cfg = SMALL_CATALOGUE["spread"][0]
    ev = make(tmp_path, pan, "nl")
    real = interface.os.write
    monkeypatch.setattr(interface.os, "write", lambda fd, data: real(fd, data[:-1]) if data.endswith(b"\n") and b'"sha256"' in data else real(fd, data))
    with pytest.raises(interface.DurabilityError):
        ev("spread", cfg)
    monkeypatch.setattr(interface.os, "write", real)
    f = ev._result_file("spread", model.ModelPath.of(cfg))
    assert not f.read_bytes().endswith(b"\n")
    rep = sweep.report(cache, evaluator=make(tmp_path, pan, "nl"))["portfolios"]["spread"]
    assert rep["files_with_unconfirmed_writes"] == 1 and rep["outstanding_technical_incidents"] == 0 and not rep["files_clean"]
    good = make(tmp_path, pan, "nl")
    assert good("spread", cfg)[1] is None and good.stats["durability_retries"] == 1 and f.read_bytes().endswith(b"\n")
    good("spread", SMALL_CATALOGUE["spread"][1])                           # the next record starts on its own line
    assert len(f.read_text().splitlines()) == 2 and sweep.report(cache, evaluator=make(tmp_path, pan, "nl"))["portfolios"]["spread"]["damaged_lines"] == 0


def test_rows_without_monthly_series_never_mix_with_a_table_and_are_never_released(tmp_path, pan, small):
    full = make(tmp_path, pan, "ms")
    bare = interface.BondEvaluator(tmp_path / "ms", panel=pan, calendar=CAL, store_series=False)
    assert bare.result_ns != full.result_ns and bare.version != full.version          # another folder, another version name
    cfg = SMALL_CATALOGUE["spread"][0]
    assert bare("spread", cfg) == full("spread", cfg)
    f = full._result_file("spread", model.ModelPath.of(cfg))
    assert len(f.read_text().splitlines()) == 1 and "series" in json.loads(f.read_text())["private"]
    row = json.loads(f.read_text()); del row["private"]["series"]; row["sha256"] = interface.record_digest(row)
    assert interface.binding_problem(row, "spread", f.stem, full.version) == "monthly series missing or incomplete"
    part = json.loads(f.read_text()); del part["private"]["series"]["turnover"]; part["sha256"] = interface.record_digest(part)
    assert interface.binding_problem(part, "spread", f.stem, full.version) == "monthly series missing or incomplete"
    f.write_text(json.dumps(row) + "\n")                                   # a bare row placed in the full table's file
    sweep.run(tmp_path / "ms", "a", evaluator=make(tmp_path, pan, "ms"), log=lambda s: None)
    rel = sweep.release(tmp_path / "ms", n_paths=3, per_path=1, seed=26, evaluator=make(tmp_path, pan, "ms"))
    assert rel["coverage_complete"] and not rel["accepted"] and rel["coverage"]["spread"]["rejected_records"] == 1     # whatever the sample
    sweep.run(tmp_path / "ms", "b", evaluator=interface.BondEvaluator(tmp_path / "ms", panel=pan, calendar=CAL, store_series=False), log=lambda s: None)
    bare_rel = sweep.release(tmp_path / "ms", n_paths=3, per_path=2, seed=1, evaluator=interface.BondEvaluator(tmp_path / "ms", panel=pan, calendar=CAL, store_series=False))
    assert bare_rel["coverage_complete"] and bare_rel["files_clean"] and not bare_rel["rows_carry_monthly_series"] and not bare_rel["accepted"]


def test_repair_refuses_to_run_beside_a_writer(tmp_path, pan, small):
    import fcntl
    cache = tmp_path / "rp"
    ev = make(tmp_path, pan, "rp")
    sweep.run(cache, "a", evaluator=ev, log=lambda s: None, max_settings=20)
    f = next((cache / "results").rglob("spread/*.jsonl"))
    whole = f.read_text()
    f.write_text(whole + whole.splitlines()[0] + "\n")
    held = open(cache / "fits" / ev.fit_ns / f.stem / "sweep.lock", "a")   # a sweep process is working on this model path
    fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
    with pytest.raises(SystemExit, match="all writers stopped"):
        sweep.repair(cache, evaluator=make(tmp_path, pan, "rp"))
    assert f.read_text() == whole + whole.splitlines()[0] + "\n" and not list(f.parent.glob("*.before_repair.*"))
    held.close()
    writer = open(str(f) + ".lock", "a"); fcntl.flock(writer, fcntl.LOCK_EX | fcntl.LOCK_NB)    # an evaluator is in the middle of a write
    with pytest.raises(SystemExit, match="all writers stopped"):
        sweep.repair(cache, evaluator=make(tmp_path, pan, "rp"))
    writer.close()
    assert sweep.repair(cache, evaluator=make(tmp_path, pan, "rp")) == {"files_rewritten": 1, "lines_dropped": 1} and f.read_text() == whole
