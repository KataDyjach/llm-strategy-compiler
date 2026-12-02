"""The optimizer-facing evaluator and its caches.

    ev = BondEvaluator(cache_dir)            # reads the search months only
    ev(strategy, canonical_config)           # -> (score in integer millionths, None) or (None, error code)
    ev.version                               # explicit version string, recorded by the runner in meta.json

What leaves this object is one integer or one of FIT_FAILED, PORTFOLIO_FAILED, UNDEFINED_SCORE (page 9). Monthly returns,
costs, unrounded scores and sensitivity measures are written to the cache directory only (ev.private_record reads them for
validation and later reporting; it is not part of the search interface).

A deterministic financial failure (a fit that does not converge, an empty portfolio side, a score with no finite value) is a
cached result. Any other exception is a technical incident: it is appended to incidents.jsonl, nothing is cached, and the
exception is raised again, so the caller can retry the same slot (page 9)."""
from __future__ import annotations

import json
import os
import platform
import time
import traceback
from collections import OrderedDict
from pathlib import Path

import numpy as np

from . import als, catalogue, config as C, data, model, portfolio as P


def record_digest(r: dict) -> str:
    """Fingerprint of a whole stored record (every field but the fingerprint itself), so that a record whose private part
    was damaged or exchanged is recognised even when its key and score look right."""
    import hashlib
    return hashlib.sha256(json.dumps({k: v for k, v in r.items() if k != "sha256"}, sort_keys=True).encode()).hexdigest()


class DurabilityError(OSError):
    """A result was written but its arrival on disk could not be confirmed (the write or the flush failed)."""


def unconfirmed_marker(result_file) -> Path:
    return Path(str(result_file) + ".unconfirmed")


class FrozenTableMiss(LookupError):
    """A read-only evaluator was asked for a setting its table does not hold."""


SERIES_FIELDS = ("gross", "trade", "exposure", "trade_scaled", "turnover")


def binding_problem(r, strategy: str, path_key: str, version: str, require_series: bool = True):
    """None if a stored record belongs where it was found, else the reason it does not. A record is bound to the canonical
    key DERIVED from its own stored configuration, to the strategy and model path of the file that holds it, and to the
    evaluator version; its public result must be one integer score that is the rounding of its stored unrounded score, or
    one fixed error code."""
    try:
        if not isinstance(r, dict) or r.get("strategy") != strategy:
            return "strategy"
        cfg = catalogue.canonical(strategy, r["config"])
        if cfg != r["config"]:
            return "stored configuration is not canonical"
        if catalogue.key(strategy, cfg) != r.get("key"):
            return "key does not belong to the stored configuration"
        if model.ModelPath.of(cfg).key != path_key:
            return "model path"
        if r.get("version") != version:
            return "evaluator version"
        score, err = r.get("score_millionths"), r.get("error")
        if err is None:
            if type(score) is not int or P.millionths(float(r["score_repr"])) != score or "private" not in r:
                return "score does not match its stored unrounded value"
            series = r["private"].get("series")
            if require_series:                                  # every finite row of a table carries its monthly fields
                if not isinstance(series, dict) or set(series) != set(SERIES_FIELDS) or len({len(series[k]) for k in SERIES_FIELDS}) != 1:
                    return "monthly series missing or incomplete"
            if series is not None:                              # the stored monthly series must reproduce the stored score
                net = np.asarray(series["gross"], dtype=float) - C.COST_RATE * np.asarray(series["trade"], dtype=float)
                a = int(r["private"]["scored_from"]); x = net[a: a + int(r["private"]["scored_months"])]
                s = float(r["score_repr"])
                if abs(P.sharpe(x) - s) > C.PRIVATE_SERIES_TOL * max(1.0, abs(s)):
                    return "monthly series do not reproduce the score"
        elif err not in C.ERRORS or score is not None:
            return "result is neither a score nor a fixed error code"
        if r.get("sha256") != record_digest(r):
            return "record fingerprint"
    except Exception:
        return "malformed record"
    return None


def read_result_file(path, strategy: str, path_key: str, version: str, require_series: bool = True) -> dict:
    """The one treatment of a result file, used by the evaluator, the coverage report and the verifier.
    records     key -> record, for records that pass binding_problem (the first one of each key)
    damaged     lines that are not complete JSON (a write cut short by a crash): ignored, the setting counts as not computed
    rejected    complete records that fail the binding: ignored likewise
    duplicates  further lines for a key already read, with the same public result: ignored
    conflicts   keys with two different public results: never used silently (the evaluator stops; the release check fails)"""
    out = {"records": {}, "damaged": 0, "rejected": [], "duplicates": 0, "conflicts": [], "bytes": 0}
    path = Path(path)
    out["unconfirmed"] = unconfirmed_marker(path).exists()      # a write to this file failed and has not been made good yet
    if not path.exists():
        return out
    raw = path.read_bytes()
    out["bytes"] = len(raw)
    for n, line in enumerate(raw.split(b"\n"), 1):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except ValueError:
            out["damaged"] += 1
            continue
        why = binding_problem(r, strategy, path_key, version, require_series)
        if why:
            out["rejected"].append({"line": n, "why": why})
            continue
        k = r["key"]
        if k in out["records"]:
            old = out["records"][k]
            if (old["score_millionths"], old["error"]) == (r["score_millionths"], r["error"]):
                out["duplicates"] += 1
            elif k not in out["conflicts"]:
                out["conflicts"].append(k)
            continue
        out["records"][k] = r
    return out


class BondEvaluator:
    def __init__(self, cache_dir, root=None, panel: data.Panel | None = None, calendar: C.Calendar = C.SEARCH,
                 store_series: bool = True, max_paths_in_memory: int = 8, read_only: bool = False, locking: bool = True):
        """read_only: serve a finished table and never write; a setting the table lacks raises FrozenTableMiss.
        locking: writers to one result file take turns through a file lock (flock). With locking=False the caller promises
        that this object is the only writer of the cache directory."""
        self.read_only, self.locking = read_only, locking
        self.root = Path(root or C.ROOT)
        self.calendar = calendar
        self.panel = panel if panel is not None else data.load_search_panel(self.root, calendar)
        if self.panel.T != calendar.n_months:
            raise ValueError(f"the panel has {self.panel.T} months, the calendar needs {calendar.n_months}")
        if self.panel.sealed_from != calendar.last_book:
            raise ValueError("the return of the last book month must be hidden in search mode")
        if str(self.panel.months[-1]) > C.SEARCH_LAST_MONTH:
            raise ValueError(f"the panel ends in {self.panel.months[-1]}; this evaluator serves the search period only (to {C.SEARCH_LAST_MONTH})")
        self.cache_dir = Path(cache_dir)
        self.store_series = store_series
        dfp = data.data_fingerprint(self.panel)
        env = C.environment()
        self.fingerprints = {"code": C.code_fingerprint(), "model_code": C.code_fingerprint(C.MODEL_SOURCE_FILES), "data": dfp,
                             "domain": C.sha256_file(C.V46 / "domain.py"), "calendar": repr(calendar),
                             "als": [C.ALS_TOL, C.ALS_MAX_ITER], "environment": env}
        envs = json.dumps(env, sort_keys=True)                  # results of two machines or two numpy versions never share a folder
        self.fit_ns = _short(self.fingerprints["model_code"], dfp, repr(calendar), C.ALS_TOL, C.ALS_MAX_ITER, envs)
        mode = () if store_series else ("rows without monthly series",)   # that storage mode never shares a folder with full rows
        self.result_ns = _short(self.fingerprints["code"], dfp, self.fingerprints["domain"], repr(calendar), envs, *mode)
        self.version = f"{C.EVALUATOR_NAME}/{C.EVALUATOR_RELEASE}/results-{self.result_ns}/fits-{self.fit_ns}"
        self._fits = OrderedDict(); self._max_paths = max_paths_in_memory
        self._targets = OrderedDict()
        self._results = OrderedDict()         # (strategy, path key) -> {key: record}; the least recently used are dropped
        self._max_result_stores = 2 * max_paths_in_memory
        self._store_bytes = {}                # (strategy, path key) -> size of the file when it was last read
        self.stats = {"cache_hits": 0, "fresh": 0, "fits_computed": 0, "fits_loaded": 0, "seconds_fresh": 0.0, "damaged_lines": 0,
                      "rejected_records": 0, "duplicate_lines": 0, "stored_by_another_writer": 0}
        if not read_only:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            self._write_manifest()

    # ------------------------------------------------------------------ public
    def __call__(self, strategy, config):
        return self.evaluate(strategy, config)

    def evaluate(self, strategy: str, config: dict):
        rec = self._record(strategy, config)
        return (rec["score_millionths"], None) if rec["error"] is None else (None, rec["error"])

    # ------------------------------------------------------------------ private side (validation and later reporting)
    def private_record(self, strategy: str, config: dict) -> dict:
        """The full stored record of a configuration (evaluating it if needed). Not for any search method."""
        return self._record(strategy, config)

    def series(self, strategy: str, config: dict, order: str = "dollar_first", keep_holdings: bool = False):
        """Recompute targets and the account of one configuration (no cache write). For validation only."""
        cfg = catalogue.canonical(strategy, config)
        path = model.ModelPath.of(cfg)
        targets = self._targets_of(strategy, cfg, path)
        return P.account(self.panel, targets, cfg["smoothing"], order=order, keep_holdings=keep_holdings)

    def fits(self, path: model.ModelPath) -> dict:
        return self._path_fits(path)

    # ------------------------------------------------------------------ evaluation
    def _record(self, strategy, config):
        cfg = catalogue.canonical(strategy, config)
        if cfg != config:
            raise ValueError("the evaluator accepts canonical configurations only (the runner canonicalises)")
        key = catalogue.key(strategy, cfg)
        path = model.ModelPath.of(cfg)
        try:
            store = self._result_store(strategy, path)
        except DurabilityError as e:                            # an earlier failed write could not be made good: not served
            self._incident(key, e)
            raise
        if key in store:
            self.stats["cache_hits"] += 1
            return store[key]
        if self.read_only:
            raise FrozenTableMiss(key)
        t0 = time.perf_counter()
        rec = {"key": key, "strategy": strategy, "config": cfg, "version": self.version, "error": None, "error_detail": None,
               "score_millionths": None, "score_repr": None}
        try:
            try:
                targets = self._targets_of(strategy, cfg, path)
                acc = P.account(self.panel, targets, cfg["smoothing"])
                sel = P.scored(acc, self.calendar)
                score = P.sharpe(acc.net[sel])
                rec["score_repr"] = repr(score)
                rec["score_millionths"] = P.millionths(score)
                rec["private"] = self._private(acc, sel, targets)
            except als.FitFailed as e:
                rec["error"], rec["error_detail"] = "FIT_FAILED", str(e)
            except P.PortfolioFailed as e:
                rec["error"], rec["error_detail"] = "PORTFOLIO_FAILED", str(e)
            except P.UndefinedScore as e:
                rec["error"], rec["error_detail"] = "UNDEFINED_SCORE", str(e)
            rec["seconds"] = round(time.perf_counter() - t0, 4)
            rec["sha256"] = record_digest(rec)
            rec = self._persist(strategy, path, rec)            # a failed write is a technical incident too: nothing counts as stored
        except Exception as e:                                  # technical incident: logged, not cached, raised again
            self._incident(key, e)
            raise
        self.stats["fresh"] += 1; self.stats["seconds_fresh"] += rec["seconds"]
        return rec

    def _private(self, acc, sel, targets):
        out = {"first_month": str(self.panel.months[int(acc.t[0])]), "scored_from": int(np.argmax(sel)), "scored_months": int(sel.sum()),
               "sharpe_dollar_cost_gross_sd": _safe(P.sharpe, acc.net[sel], acc.gross[sel]),
               "sharpe_scaled_cost_net_sd": _safe(P.sharpe, acc.net_scaled_cost[sel]),
               "sharpe_scaled_cost_gross_sd": _safe(P.sharpe, acc.net_scaled_cost[sel], acc.gross[sel]),
               "sharpe_gross": _safe(P.sharpe, acc.gross[sel]),
               "events": _events(targets)}
        if self.store_series:
            out["series"] = {"gross": acc.gross.tolist(), "trade": acc.trade.tolist(), "exposure": acc.exposure.tolist(),
                             "trade_scaled": acc.trade_scaled.tolist(),
                             "turnover": [None if np.isnan(x) else float(x) for x in acc.turnover]}     # None = undefined
        return out

    def _targets_of(self, strategy, cfg, path):
        if strategy == "spread":
            tkey = (path.key, "spread", cfg["factor_mean"], cfg["entry_fraction"], cfg["leg_weights"], cfg["retention_buffer"])
        elif strategy == "tangency":
            tkey = (path.key, "tangency", cfg["factor_mean"], cfg["covariance_history"], cfg["covariance_estimator"])
        else:
            raise ValueError(f"unknown strategy {strategy!r}")
        if tkey in self._targets:
            self._targets.move_to_end(tkey)
            return self._targets[tkey]
        fits = self._path_fits(path)
        if strategy == "spread":
            t = P.spread_targets(self.panel, fits, path, self.calendar, cfg["factor_mean"], cfg["entry_fraction"],
                                 cfg["leg_weights"], cfg["retention_buffer"])
        else:
            t = P.tangency_targets(self.panel, fits, path, self.calendar, cfg["factor_mean"], cfg["covariance_history"],
                                   cfg["covariance_estimator"])
        self._targets[tkey] = t
        while len(self._targets) > 64:                      # one model path has 54 spread and 12 tangency target sets
            self._targets.popitem(last=False)
        return t

    # ------------------------------------------------------------------ fit cache: by model path and refit month
    def _path_dir(self, path):
        return self.cache_dir / "fits" / self.fit_ns / path.key

    def _path_fits(self, path: model.ModelPath) -> dict:
        if path.key in self._fits:
            self._fits.move_to_end(path.key)
            got = self._fits[path.key]
            if isinstance(got, als.FitFailed):
                raise als.FitFailed(str(got))
            return got
        d = self._path_dir(path)
        if not self.read_only:
            d.mkdir(parents=True, exist_ok=True)
        status_file = d / "path.json"
        status = json.loads(status_file.read_text()) if status_file.exists() else {"path": path.key, "status": "partial", "fits": []}
        if status["status"] == "failed":
            err = als.FitFailed(status["reason"]); self._remember(path, err); raise als.FitFailed(str(err))
        fits, prev = {}, None
        cal = self.calendar
        recorded = {r["t"] for r in status["fits"]}
        n_recorded = len(recorded)
        for t in range(cal.first_book, cal.last_book + 1):
            f = self._load_fit(d, t)
            if f is None:
                if self.read_only:
                    raise FrozenTableMiss(f"{path.key}: the fit of month position {t} is not in the cache")
                try:
                    f = model.fit_month(self.panel, path, t, prev, cal.n_init)
                except als.FitFailed as e:
                    status.update(status="failed", reason=str(e), failed_month=str(self.panel.months[t]))
                    _atomic(status_file, json.dumps(status, indent=1))
                    self._remember(path, e)
                    raise
                self._save_fit(d, f)
                self.stats["fits_computed"] += 1
            else:
                self.stats["fits_loaded"] += 1
            if t not in recorded:                               # also a fit found on disk without its record (after a stop)
                status["fits"].append(f.record()); recorded.add(t)
            fits[t] = prev = f
        if not self.read_only and (status["status"] != "complete" or len(recorded) != n_recorded):
            status["status"] = "complete"
            status["fits"].sort(key=lambda r: r["t"])
            _atomic(status_file, json.dumps(status, indent=1))
        self._remember(path, fits)
        return fits

    def _remember(self, path, value):
        self._fits[path.key] = value
        while len(self._fits) > self._max_paths:
            self._fits.popitem(last=False)

    @staticmethod
    def _save_fit(d, f):
        import threading
        tmp = d / f"t{f.t:03d}.{os.getpid()}.{threading.get_ident()}.tmp.npz"
        np.savez(tmp, t=f.t, first=f.first, gamma=f.gamma, factors=f.factors, payoffs=f.payoffs, iterations=f.iterations,
                 last_change=f.last_change, converged=f.converged, start=f.start, seconds=f.seconds,
                 payoff_identity_gap=f.payoff_identity_gap)
        os.replace(tmp, d / f"t{f.t:03d}.npz")

    @staticmethod
    def _load_fit(d, t):
        p = d / f"t{t:03d}.npz"
        if not p.exists():
            return None
        with np.load(p, allow_pickle=False) as z:
            return model.MonthFit(int(z["t"]), int(z["first"]), z["gamma"], z["factors"], z["payoffs"], int(z["iterations"]),
                                  float(z["last_change"]), bool(z["converged"]), str(z["start"]), float(z["seconds"]),
                                  float(z["payoff_identity_gap"]))

    # ------------------------------------------------------------------ result cache: by strategy and canonical settings
    def _result_file(self, strategy, path):
        return self.cache_dir / "results" / self.result_ns / strategy / f"{path.key}.jsonl"

    def _result_store(self, strategy, path, refresh: bool = False):
        k = (strategy, path.key)
        if k not in self._results or refresh:
            f = self._result_file(strategy, path)
            if unconfirmed_marker(f).exists():                  # make the failed write good before believing the file
                self._confirm_durable(f)
            got = read_result_file(f, strategy, path.key, self.version, self.store_series)
            if got["conflicts"]:
                raise RuntimeError(f"the result cache holds two different results for {got['conflicts'][0]}")
            if not refresh:
                self.stats["damaged_lines"] += got["damaged"]; self.stats["rejected_records"] += len(got["rejected"])
                self.stats["duplicate_lines"] += got["duplicates"]
            self._results[k] = got["records"]
            self._store_bytes[k] = got["bytes"]
            while len(self._results) > self._max_result_stores:
                old, _ = self._results.popitem(last=False)
                self._store_bytes.pop(old, None)
        self._results.move_to_end(k)
        return self._results[k]

    def _confirm_durable(self, f):
        """Retry the durability operation that failed for this file: end a last line that lacks its newline, flush the
        file to disk, and only then retire the marker. A read-only object cannot do this and refuses the file."""
        marker = unconfirmed_marker(f)
        if not marker.exists():
            return
        if self.read_only:
            raise DurabilityError(f"{f} holds a write that was never confirmed on disk; open the cache with a writer first")
        import fcntl
        lock = open(str(f) + ".lock", "a")
        try:
            if self.locking:
                fcntl.flock(lock, fcntl.LOCK_EX)
            if not marker.exists():
                return
            try:
                if Path(f).exists():
                    fd = os.open(f, os.O_RDWR | os.O_APPEND)
                    try:
                        size = os.fstat(fd).st_size
                        if size and os.pread(fd, 1, size - 1) != b"\n":
                            os.write(fd, b"\n")
                        os.fsync(fd)
                    finally:
                        os.close(fd)
            except OSError as e:
                raise DurabilityError(f"the flush of {f} failed again: {e}") from e
            os.replace(marker, f"{marker}.resolved.{time.time_ns()}")
            self.stats["durability_retries"] = self.stats.get("durability_retries", 0) + 1
        finally:
            lock.close()

    def _persist(self, strategy, path, rec):
        """Store one new record. Under the file's lock: if another writer has added to the file since this object read it,
        read it again first; if the key is there now, use the stored record and write nothing (no duplicate). Otherwise
        append the record in one write and flush it to disk. Returns the record that now stands for the key."""
        import fcntl
        f = self._result_file(strategy, path); f.parent.mkdir(parents=True, exist_ok=True)
        k = (strategy, path.key)
        lock = open(str(f) + ".lock", "a")
        try:
            if self.locking:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                except OSError as e:
                    raise OSError(f"file locking is not available for {f} ({e}); use one writer only and locking=False") from e
            if unconfirmed_marker(f).exists():                  # never append behind a write that was not confirmed
                lock.close(); self._confirm_durable(f); lock = open(str(f) + ".lock", "a")
                if self.locking:
                    fcntl.flock(lock, fcntl.LOCK_EX)
            size = f.stat().st_size if f.exists() else 0
            if size != self._store_bytes.get(k, 0):
                store = self._result_store(strategy, path, refresh=True)
                if rec["key"] in store:
                    old = store[rec["key"]]
                    if (old["score_millionths"], old["error"]) != (rec["score_millionths"], rec["error"]):
                        raise RuntimeError(f"another writer stored a different result for {rec['key']}")
                    self.stats["stored_by_another_writer"] += 1
                    return old
            line = (json.dumps(rec, sort_keys=True) + "\n").encode()
            if size:
                with open(f, "rb") as h:
                    h.seek(-1, os.SEEK_END)
                    if h.read(1) != b"\n":                       # the last record was cut short: start on a new line
                        line = b"\n" + line
            fd = os.open(f, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)   # the whole record in one write, then to disk
            try:
                try:
                    if os.write(fd, line) != len(line):
                        raise OSError(f"short write to {f}")
                    os.fsync(fd)
                except OSError as e:                              # written or not, this record is not confirmed: say so on disk
                    try:
                        with open(unconfirmed_marker(f), "a") as m:
                            m.write(json.dumps({"key": rec["key"], "error": str(e), "time": time.strftime("%Y-%m-%dT%H:%M:%S")}) + "\n")
                    except OSError:
                        pass
                    raise DurabilityError(f"result for {rec['key']} not confirmed on disk: {e}") from e
            finally:
                os.close(fd)
            self._results[k][rec["key"]] = rec
            self._store_bytes[k] = size + len(line)
            return rec
        finally:
            lock.close()

    def _incident(self, key, e):
        line = (json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "key": key, "type": type(e).__name__, "message": str(e),
                            "traceback": traceback.format_exc()[-2000:], "version": self.version}) + "\n").encode()
        f = self.cache_dir / "incidents.jsonl"
        if f.exists() and f.stat().st_size:
            with open(f, "rb") as h:
                h.seek(-1, os.SEEK_END)
                if h.read(1) != b"\n":                           # an earlier entry was cut short: this one starts on its own line
                    line = b"\n" + line
        fd = os.open(f, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            os.write(fd, line)
        finally:
            os.close(fd)

    def _write_manifest(self):
        import pandas, sys
        m = {"evaluator": C.EVALUATOR_NAME, "release": C.EVALUATOR_RELEASE, "version": self.version, "fingerprints": self.fingerprints,
             "source_files": {n: C.sha256_file(C.HERE / n) for n in C.SOURCE_FILES}, "inputs": self.panel.fingerprint,
             "validated_against_reference": C.REFERENCE_SHA256, "cost_rate": C.COST_RATE,
             "environment": {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pandas.__version__,
                             "platform": platform.platform()}}
        _atomic(self.cache_dir / f"manifest_{self.result_ns}.json", json.dumps(m, indent=1))

    # ------------------------------------------------------------------ coverage (page 17)
    def coverage(self, strategy: str) -> dict:
        """Counts of valid, failed and unevaluated catalogue entries, from the result cache. Runs no backtest."""
        valid = failed = 0
        errors = {}
        for path in model.all_paths():
            got = read_result_file(self._result_file(strategy, path), strategy, path.key, self.version, self.store_series)
            for r in got["records"].values():
                if r["error"] is None:
                    valid += 1
                else:
                    failed += 1; errors[r["error"]] = errors.get(r["error"], 0) + 1
        total = sum(1 for _ in catalogue.enumerate_configs(strategy))
        return {"strategy": strategy, "catalogue": total, "valid": valid, "failed": failed, "failed_by_code": errors,
                "unevaluated": total - valid - failed, "complete": total == valid + failed}


def _short(*parts) -> str:
    import hashlib
    return hashlib.sha256(json.dumps([str(p) for p in parts]).encode()).hexdigest()[:16]


def _atomic(path, text):
    import threading
    tmp = Path(f"{path}.{os.getpid()}.{threading.get_ident()}.tmp")      # a name of its own, so two writers never share one
    tmp.write_text(text)
    os.replace(tmp, path)


def _safe(fn, *a):
    try:
        return fn(*a)
    except P.UndefinedScore:
        return None


def _events(targets):
    out = {}
    for mt in targets:
        for k, v in mt.log.items():
            if k in ("both_sides",) and v:
                out[k] = out.get(k, 0) + int(v)
            elif k in ("pinv", "bond_map_pinv", "equal_weight_fallback_long", "equal_weight_fallback_short") and v:
                out[k] = out.get(k, 0) + 1
    conds = [mt.log["cond"] for mt in targets if "cond" in mt.log]
    if conds:
        out["max_cond"] = float(max(conds))
    return out
