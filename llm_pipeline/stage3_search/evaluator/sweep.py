"""The search-period score table: every catalogue setting through the same public call the optimizers use,
BondEvaluator(strategy, canonical_config), stored in the evaluator's result cache (protocol page 17).

    python -m llm_pipeline.stage3_search.evaluator.sweep run    <cache_dir> --job NAME [--shard i/n] [--strategies spread,tangency] [--max-settings N]
    python -m llm_pipeline.stage3_search.evaluator.sweep report <cache_dir>
    python -m llm_pipeline.stage3_search.evaluator.sweep verify <cache_dir> [--paths 3] [--per-path 6] [--seed 1]

    python -m llm_pipeline.stage3_search.evaluator.sweep release <cache_dir> [--paths 3] [--per-path 8] [--seed 1]
    python -m llm_pipeline.stage3_search.evaluator.sweep repair  <cache_dir>

run     walks the 192 model paths in fixed order (a shard takes every n-th path), and for each path all its spread and
        tangency settings. A setting already stored is a lookup. A reproducible financial failure is stored like a score.
        A technical error, including a failed write, is logged (incidents.jsonl), counted, left unstored, and tried again
        by the next run. Stop: create the file <cache_dir>/sweep/STOP_<NAME> (checked before every setting) or send
        SIGTERM. Resume: the same command with a new --job name. Exit status 0 only for a finished run without incidents.
        Locking: one process holds a model path at a time (flock on fits/<namespace>/<path>/sweep.lock) and every write
        to a result file is made under that file's lock. Where the file system has no flock the run stops, unless
        --single-writer is given, which is the promise that no other process writes to the cache.
report  KEY COVERAGE per portfolio: finite scores, failures by code, settings not computed; and the physical state of the
        files: damaged lines, rejected records (a record whose key, strategy, model path, version or score does not
        belong to its stored configuration), duplicate lines, conflicting records, outstanding technical incidents.
verify  takes sampled settings FROM THE CATALOGUE (never from stored rows), recomputes them from nothing in a temporary
        cache and compares: the public result must be identical, the unrounded score and monthly series must agree
        within config.PRIVATE_SERIES_TOL. A sampled setting with no valid stored record is a failure.
release the acceptance check for a table: coverage complete, files physically clean (no damaged, rejected, duplicate or
        conflicting line, no outstanding incident) and the verification sample in agreement. Exit status 0 only then.
repair  rewrites each result file with its valid records only (the old file is kept beside it as *.before_repair).
One treatment of files everywhere (interface.read_result_file): damaged and rejected lines and identical duplicates are
ignored by every reader and the affected setting is computed again; none of them is acceptable in a released table.
No score, rank or best setting is printed or logged by any command."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import random
import resource
import signal
import sys
import tempfile
import time
from pathlib import Path

from . import catalogue, interface, model


def _rss_mb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(r / (1024 * 1024 if sys.platform == "darwin" else 1024), 1)


def _buckets(strategies):
    out = {}
    for strategy in strategies:
        for c in catalogue.enumerate_configs(strategy):
            out.setdefault((model.ModelPath.of(c).key, strategy), []).append(c)
    return out


def _dir_bytes(d: Path) -> int:
    total = 0
    for f in (d.rglob("*") if d.exists() else ()):
        try:
            if f.is_file():
                total += f.stat().st_size
        except OSError:                                        # a temporary file another writer has just renamed
            pass
    return total


def run(cache_dir, job: str, shard=(0, 1), strategies=("spread", "tangency"), max_settings=None, evaluator=None, log=print,
        single_writer: bool = False) -> dict:
    ev = evaluator or interface.BondEvaluator(cache_dir, locking=not single_writer)
    cache_dir = Path(cache_dir)
    sweep_dir = cache_dir / "sweep"; sweep_dir.mkdir(parents=True, exist_ok=True)
    stop_file = sweep_dir / f"STOP_{job}"
    if stop_file.exists():
        raise SystemExit(f"STOP: {stop_file} exists; start again under a new --job name")
    stop = {"flag": False}
    try:
        signal.signal(signal.SIGTERM, lambda *a: stop.update(flag=True))
    except ValueError:
        pass                                                   # not the main thread (tests)
    paths = [p for i, p in enumerate(model.all_paths()) if i % shard[1] == shard[0]]
    buckets = _buckets(strategies)
    total = sum(len(buckets[(p.key, s)]) for p in paths for s in strategies)
    c = {"job": job, "evaluator_version": ev.version, "shard": f"{shard[0]}/{shard[1]}", "strategies": list(strategies), "paths_total": len(paths),
         "settings_total": total, "paths_done": 0, "paths_busy": 0, "settings_done": 0, "fresh": 0, "lookups": 0, "finite": 0, "failures": {},
         "technical_incidents": 0, "stopped": False}
    results_root = cache_dir / "results" / ev.result_ns
    fits_root = cache_dir / "fits" / ev.fit_ns
    bytes_before = _dir_bytes(results_root) + _dir_bytes(fits_root)
    t0 = time.time()
    log(json.dumps({"event": "start", **{k: c[k] for k in ("job", "evaluator_version", "shard", "paths_total", "settings_total")}}))
    for p in paths:
        if stop["flag"] or stop_file.exists() or (max_settings is not None and c["settings_done"] >= max_settings):
            c["stopped"] = True
            break
        (fits_root / p.key).mkdir(parents=True, exist_ok=True)
        lock = open(fits_root / p.key / "sweep.lock", "a")
        try:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                c["paths_busy"] += 1                           # another process holds this path; a later run picks it up
                continue
            except OSError as e:
                if not single_writer:
                    raise SystemExit(f"STOP: file locking is not available in {fits_root} ({e}). Run one process only, with --single-writer")
            for strategy in strategies:
                for n, cfg in enumerate(buckets[(p.key, strategy)]):
                    if stop["flag"] or stop_file.exists():      # before every setting
                        c["stopped"] = True
                    if c["stopped"] or (max_settings is not None and c["settings_done"] >= max_settings):
                        c["stopped"] = True
                        break
                    before = ev.stats["fresh"]
                    try:
                        score, err = ev(strategy, cfg)
                    except Exception:                          # logged by the evaluator; not stored; retried by the next run
                        c["technical_incidents"] += 1
                        continue
                    c["settings_done"] += 1
                    c["fresh" if ev.stats["fresh"] > before else "lookups"] += 1
                    if err is None:
                        c["finite"] += 1
                    else:
                        c["failures"][err] = c["failures"].get(err, 0) + 1
                if c["stopped"]:
                    break
        finally:
            lock.close()
        if c["stopped"]:
            break
        c["paths_done"] += 1
        el = time.time() - t0
        left = len(paths) - c["paths_done"] - c["paths_busy"]
        log(json.dumps({"event": "path", "paths_done": c["paths_done"], "paths_total": len(paths), "settings_done": c["settings_done"],
                        "fresh": c["fresh"], "lookups": c["lookups"], "finite": c["finite"], "failures": c["failures"],
                        "technical_incidents": c["technical_incidents"], "elapsed_s": round(el, 1),
                        "eta_s": round(el / c["paths_done"] * left, 1), "peak_rss_mb": _rss_mb()}))
    c.update(wall_seconds=round(time.time() - t0, 2), cpu_seconds=round(time.process_time(), 2), peak_rss_mb=_rss_mb(),
             bytes_written=_dir_bytes(results_root) + _dir_bytes(fits_root) - bytes_before,
             fits_computed=ev.stats["fits_computed"], fits_loaded=ev.stats["fits_loaded"])
    (sweep_dir / f"run_{job}_shard{shard[0]}of{shard[1]}.json").write_text(json.dumps(c, indent=1))
    log(json.dumps({"event": "stopped" if c["stopped"] else "end", **{k: v for k, v in c.items() if k != "strategies"}}))
    return c


def _incident_keys(cache_dir, version):
    keys = set()
    inc = Path(cache_dir) / "incidents.jsonl"
    if inc.exists():
        for l in inc.read_text().splitlines():
            try:
                e = json.loads(l)
            except ValueError:
                continue
            if e.get("version") == version:
                keys.add(e["key"])
    return keys


def report(cache_dir, evaluator=None) -> dict:
    ev = evaluator or interface.BondEvaluator(cache_dir)
    cache_dir = Path(cache_dir)
    out = {"evaluator_version": ev.version, "fingerprints": ev.fingerprints, "portfolios": {}}
    incidents = _incident_keys(cache_dir, ev.version)
    path_keys = [p.key for p in model.all_paths()]
    with_results = set()
    for strategy in ("spread", "tangency"):
        want = {}
        for c in catalogue.enumerate_configs(strategy):
            want.setdefault(model.ModelPath.of(c).key, set()).add(catalogue.key(strategy, c))
        total = sum(len(v) for v in want.values())
        finite = damaged = rejected = duplicates = conflicts = stray = unconfirmed = not_flushable = 0
        failures, valid_keys = {}, set()
        d = cache_dir / "results" / ev.result_ns / strategy
        files = {f.stem: f for f in d.glob("*.jsonl")} if d.exists() else {}
        files_outside = sorted(set(files) - set(path_keys))
        for pk in path_keys:
            got = interface.read_result_file(d / f"{pk}.jsonl", strategy, pk, ev.version, ev.store_series)
            damaged += got["damaged"]; rejected += len(got["rejected"]); duplicates += got["duplicates"]; conflicts += len(got["conflicts"])
            unconfirmed += int(got["unconfirmed"])
            if (d / f"{pk}.jsonl").exists():                   # a durability operation that succeeds now, for every file
                try:
                    fd = os.open(d / f"{pk}.jsonl", os.O_RDONLY)
                    try:
                        os.fsync(fd)
                    finally:
                        os.close(fd)
                except OSError:
                    not_flushable += 1
            if got["records"]:
                with_results.add(pk)
            for k, r in got["records"].items():
                if k not in want.get(pk, ()) or k in got["conflicts"]:
                    stray += int(k not in want.get(pk, ()))
                    continue
                valid_keys.add(k)
                if r["error"] is None:
                    finite += 1
                else:
                    failures[r["error"]] = failures.get(r["error"], 0) + 1
        outstanding = len([k for k in incidents if k.startswith(strategy + "|") and k not in valid_keys])
        covered = len(valid_keys) == total
        clean = not (damaged or rejected or duplicates or conflicts or stray or files_outside or outstanding or unconfirmed or not_flushable)
        out["portfolios"][strategy] = {
            "catalogue": total, "finite_scores": finite, "reproducible_failures": failures, "not_computed": total - len(valid_keys),
            "damaged_lines": damaged, "rejected_records": rejected, "duplicate_lines": duplicates, "conflicting_records": conflicts,
            "records_outside_catalogue": stray, "files_outside_catalogue": len(files_outside),
            "outstanding_technical_incidents": outstanding,
            "files_with_unconfirmed_writes": unconfirmed, "files_failing_flush_check": not_flushable,
            "coverage_complete": covered, "files_clean": clean, "complete": covered and clean}
    out["model_paths_with_results"] = len(with_results)
    out["model_paths_total"] = len(path_keys)
    out["coverage_complete"] = all(p["coverage_complete"] for p in out["portfolios"].values())
    out["table_complete"] = all(p["complete"] for p in out["portfolios"].values())     # coverage AND clean files
    (cache_dir / "sweep").mkdir(parents=True, exist_ok=True)
    (cache_dir / "sweep" / f"coverage_{ev.result_ns}.json").write_text(json.dumps(out, indent=1))
    return out


def _close(a, b, tol) -> bool:
    """Two stored private values agree: both missing, or numbers within tol (relative and absolute), element by element."""
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, (list, tuple)):
        return isinstance(b, (list, tuple)) and len(a) == len(b) and all(_close(x, y, tol) for x, y in zip(a, b))
    return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(a)), abs(float(b)))


def raw_agreement(stored: dict, fresh: dict, tol: float = None) -> bool:
    """The unrounded score and every stored monthly series of two records of one setting agree within tol."""
    from . import config as C
    tol = C.PRIVATE_SERIES_TOL if tol is None else tol
    if stored["error"] is not None or fresh["error"] is not None:
        return stored["error"] == fresh["error"]
    if not _close(float(stored["score_repr"]), float(fresh["score_repr"]), tol):
        return False
    a, b = stored["private"].get("series"), fresh["private"].get("series")
    if (a is None) != (b is None):
        return False
    return a is None or (set(a) == set(b) and all(_close(a[k], b[k], tol) for k in a))


def verify(cache_dir, n_paths: int = 3, per_path: int = 6, seed: int = 1, evaluator=None) -> dict:
    """Cold recomputation of settings sampled from the catalogue, compared with the valid stored record of the same key."""
    ev = evaluator or interface.BondEvaluator(cache_dir)
    rng = random.Random(seed)
    root = Path(cache_dir) / "results" / ev.result_ns
    buckets = _buckets(("spread", "tangency"))
    have = sorted({pk for (pk, s) in buckets if (root / s / f"{pk}.jsonl").exists()})
    chosen = rng.sample(have, min(n_paths, len(have)))
    checked = public = raw_ok = identical = missing = 0
    with tempfile.TemporaryDirectory() as tmp:
        fresh = interface.BondEvaluator(tmp, root=ev.root, panel=ev.panel, calendar=ev.calendar, locking=False, store_series=ev.store_series)
        if fresh.version != ev.version:
            raise RuntimeError("the temporary evaluator has another version")
        for pk in chosen:
            for strategy in ("spread", "tangency"):
                f = root / strategy / f"{pk}.jsonl"
                if not f.exists():
                    continue
                stored = interface.read_result_file(f, strategy, pk, ev.version, ev.store_series)["records"]
                cfgs = buckets[(pk, strategy)]
                for cfg in rng.sample(cfgs, min(per_path, len(cfgs))):
                    checked += 1
                    old = stored.get(catalogue.key(strategy, cfg))
                    if old is None:
                        missing += 1
                        continue
                    new = fresh.private_record(strategy, cfg)
                    public += int((new["score_millionths"], new["error"]) == (old["score_millionths"], old["error"]))
                    raw_ok += int(raw_agreement(old, new))
                    identical += int(new["score_repr"] == old["score_repr"])
        return {"evaluator_version": ev.version, "model_paths_sampled": len(chosen), "settings_checked": checked, "missing_or_invalid_in_table": missing,
                "public_results_equal": public, "raw_values_within_tolerance": raw_ok, "unrounded_scores_identical": identical,
                "fits_recomputed": fresh.stats["fits_computed"], "seed": seed,
                "all_equal": checked > 0 and missing == 0 and public == checked and raw_ok == checked}


def release(cache_dir, n_paths: int = 3, per_path: int = 8, seed: int = 1, evaluator=None) -> dict:
    """The acceptance check of a table. accepted is True only if every key is covered by one valid record, the files hold
    nothing else, no incident is outstanding and the verification sample agrees."""
    ev = evaluator or interface.BondEvaluator(cache_dir)
    rep = report(cache_dir, evaluator=ev)
    ver = verify(cache_dir, n_paths, per_path, seed, evaluator=ev)
    out = {"evaluator_version": ev.version, "coverage_complete": rep["coverage_complete"], "files_clean": all(p["files_clean"] for p in rep["portfolios"].values()),
           "verification_agrees": ver["all_equal"], "coverage": rep["portfolios"], "verification": ver}
    out["rows_carry_monthly_series"] = bool(ev.store_series)             # a table stored without them is never released
    out["accepted"] = bool(out["coverage_complete"] and out["files_clean"] and out["verification_agrees"] and ev.store_series)
    (Path(cache_dir) / "sweep" / f"release_{ev.result_ns}.json").write_text(json.dumps(out, indent=1))
    return out


def repair(cache_dir, evaluator=None) -> dict:
    """Rewrite every result file that holds anything but valid unique records. The old file is renamed, not deleted.
    RUN ONLY WITH ALL WRITERS STOPPED. Each file is read and replaced under the same lock a writer takes for a write, and
    under the model path's sweep lock; if either is held by another process the repair stops and changes nothing more."""
    ev = evaluator or interface.BondEvaluator(cache_dir)
    root = Path(cache_dir) / "results" / ev.result_ns
    done = {"files_rewritten": 0, "lines_dropped": 0}
    for strategy in ("spread", "tangency"):
        for p in model.all_paths():
            f = root / strategy / f"{p.key}.jsonl"
            if not f.exists():
                continue
            path_dir = Path(cache_dir) / "fits" / ev.fit_ns / p.key
            path_dir.mkdir(parents=True, exist_ok=True)
            locks = [open(path_dir / "sweep.lock", "a"), open(str(f) + ".lock", "a")]
            try:
                for l in locks:
                    try:
                        fcntl.flock(l, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        raise SystemExit(f"STOP: a writer is working on {p.key}; repair runs only with all writers stopped")
                got = interface.read_result_file(f, strategy, p.key, ev.version, ev.store_series)
                dropped = got["damaged"] + len(got["rejected"]) + got["duplicates"] + len(got["conflicts"])
                if not dropped:
                    continue
                keep = [r for k, r in got["records"].items() if k not in got["conflicts"]]
                tmp = Path(f"{f}.{os.getpid()}.tmp")
                with open(tmp, "w") as h:
                    h.write("".join(json.dumps(r, sort_keys=True) + "\n" for r in keep)); h.flush(); os.fsync(h.fileno())
                os.replace(f, f"{f}.before_repair.{time.time_ns()}")
                os.replace(tmp, f)
                done["files_rewritten"] += 1; done["lines_dropped"] += dropped + len(got["conflicts"])
            finally:
                for l in locks:
                    l.close()
    return done


def main(argv=None):
    ap = argparse.ArgumentParser(prog="sweep")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run"); r.add_argument("cache_dir"); r.add_argument("--job", required=True); r.add_argument("--shard", default="0/1")
    r.add_argument("--strategies", default="spread,tangency"); r.add_argument("--max-settings", type=int, default=None)
    r.add_argument("--single-writer", action="store_true")
    p = sub.add_parser("report"); p.add_argument("cache_dir")
    sub.add_parser("repair").add_argument("cache_dir")
    for name in ("verify", "release"):
        v = sub.add_parser(name); v.add_argument("cache_dir"); v.add_argument("--paths", type=int, default=3)
        v.add_argument("--per-path", type=int, default=8); v.add_argument("--seed", type=int, default=1)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        i, n = (int(x) for x in a.shard.split("/"))
        if not 0 <= i < n:
            raise SystemExit("--shard i/n needs 0 <= i < n")
        c = run(a.cache_dir, a.job, (i, n), tuple(a.strategies.split(",")), a.max_settings, log=lambda s: print(s, flush=True),
                single_writer=a.single_writer)
        limited = a.max_settings is not None and c["settings_done"] >= a.max_settings
        sys.exit(0 if not c["technical_incidents"] and not c["paths_busy"] and (not c["stopped"] or limited) else 1)
    elif a.cmd == "report":
        out = report(a.cache_dir)
        print(json.dumps(out, indent=1))
    elif a.cmd == "repair":
        print(json.dumps(repair(a.cache_dir), indent=1))
    elif a.cmd == "verify":
        out = verify(a.cache_dir, a.paths, a.per_path, a.seed)
        print(json.dumps(out, indent=1))
        sys.exit(0 if out["all_equal"] else 1)
    else:
        out = release(a.cache_dir, a.paths, a.per_path, a.seed)
        print(json.dumps(out, indent=1))
        sys.exit(0 if out["accepted"] else 1)


if __name__ == "__main__":
    main()
