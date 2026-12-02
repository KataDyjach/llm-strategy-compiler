"""Resource measurements before a full sweep is projected (handoff item 7, protocol page 14).

    python -m llm_pipeline.stage3_search.evaluator.timing <cache_dir> <out_json> [representative|all192][:row,row,...]

For each model path: every monthly fit of the search period (first cold fit, early fits, fits that use all 60 months), with
iterations, convergence, seconds; the bytes its fit cache takes; then the portfolio workload of that path (all 540 spread and
120 or 60 tangency settings), timed without storing or printing any score. Fits are written to the fit cache."""
from __future__ import annotations

import json
import resource
import sys
import time

import numpy as np

from . import als, catalogue, config as C, interface, model, portfolio as P

REPRESENTATIVE = [
    (8, "duration_spread", "clipped_z_score", "rolling_60", "unrestricted"),     # the case page 14 names
    (8, "historical_volatility", "clipped_z_score", "rolling_60", "unrestricted"),
    (8, "none", "clipped_z_score", "rolling_60", "unrestricted"),
    (8, "duration_spread", "cross_sectional_rank", "expanding", "unrestricted"),
    (8, "duration_spread", "clipped_z_score", "expanding", "restricted"),
    (5, "historical_volatility", "cross_sectional_rank", "expanding", "restricted"),
    (5, "none", "cross_sectional_rank", "rolling_60", "restricted"),
    (5, "duration_spread", "cross_sectional_rank", "rolling_60", "unrestricted"),
    (3, "duration_spread", "clipped_z_score", "expanding", "unrestricted"),
    (1, "duration_spread", "cross_sectional_rank", "expanding", "restricted"),   # simpler paths
    (1, "none", "clipped_z_score", "rolling_60", "unrestricted"),
]


def main(cache_dir, out_json, which="representative"):
    ev = interface.BondEvaluator(cache_dir)
    name, _, pick = which.partition(":")
    paths = [model.ModelPath(*p) for p in REPRESENTATIVE] if name == "representative" else model.all_paths()
    if pick:                                                   # e.g. representative:0,1,2 runs those rows and adds them to the file
        paths = [paths[int(i)] for i in pick.split(",")]
    by_path = {}
    for strategy in ("spread", "tangency"):
        for c in catalogue.enumerate_configs(strategy):
            by_path.setdefault((strategy, model.ModelPath.of(c).key), []).append(c)
    out = {"evaluator_version": ev.version, "which": name, "threads": {k: __import__("os").environ.get(k) for k in
           ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS")}, "paths": []}
    import os
    if pick and os.path.exists(out_json):
        old = json.load(open(out_json))
        if old.get("evaluator_version") == ev.version:
            out["paths"] = [r for r in old["paths"] if r["path"] not in {p.key for p in paths}]
    t_all = time.time()
    for path in paths:
        row = {"path": path.key}
        t0 = time.perf_counter(); c0 = time.process_time(); done_before = ev.stats["fits_computed"]
        try:
            fits = ev.fits(path)
            status = json.loads((ev._path_dir(path) / "path.json").read_text())
            recs = status["fits"]
            row.update(fit_status="complete", refits=len(fits), fit_wall_seconds=round(time.perf_counter() - t0, 2),
                       fit_cpu_seconds=round(time.process_time() - c0, 2),
                       fits_computed_in_this_run=ev.stats["fits_computed"] - done_before,
                       fit_seconds_sum_as_first_computed=round(sum(r["seconds"] for r in recs), 2),
                       first_fit={"seconds": recs[0]["seconds"], "iterations": recs[0]["iterations"]} if recs else None,
                       early_fits_under_60_months={"n": sum(r["t"] < 60 for r in recs), "seconds_mean": _m([r["seconds"] for r in recs if r["t"] < 60]),
                                                   "iterations_mean": _m([r["iterations"] for r in recs if 36 < r["t"] < 60])},
                       full_width_fits_60_months_or_more={"n": sum(r["t"] >= 60 for r in recs), "seconds_mean": _m([r["seconds"] for r in recs if r["t"] >= 60]),
                                                          "seconds_max": max([r["seconds"] for r in recs if r["t"] >= 60], default=None),
                                                          "iterations_mean": _m([r["iterations"] for r in recs if r["t"] >= 60]),
                                                          "iterations_max": max([r["iterations"] for r in recs if r["t"] >= 60], default=None)},
                       all_converged=all(r["converged"] for r in recs), largest_payoff_identity_gap=max([r["payoff_identity_gap"] for r in recs], default=None),
                       fit_cache_bytes=sum(f.stat().st_size for f in ev._path_dir(path).glob("*")))
        except als.FitFailed as e:
            row.update(fit_status="failed", reason=str(e), fit_wall_seconds=round(time.perf_counter() - t0, 2))
            out["paths"].append(row); _save(out, out_json); print(json.dumps(row), flush=True); continue
        for strategy in ("spread", "tangency"):
            cfgs = by_path[(strategy, path.key)]
            t0 = time.perf_counter(); failed = 0
            for c in cfgs:
                try:
                    acc = P.account(ev.panel, ev._targets_of(strategy, c, path), c["smoothing"])
                    P.sharpe(acc.net[P.scored(acc, ev.calendar)])                 # computed, not kept
                except (P.PortfolioFailed, P.UndefinedScore):
                    failed += 1
            sec = time.perf_counter() - t0
            row[f"{strategy}_workload"] = {"settings": len(cfgs), "seconds": round(sec, 2), "seconds_per_setting": round(sec / len(cfgs), 5),
                                           "deterministic_failures": failed}
        row["peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 if sys.platform != "darwin" else 1024 * 1024), 1)
        out["paths"].append(row); _save(out, out_json)
        print(json.dumps(row), flush=True)
    out["total_seconds"] = round(time.time() - t_all, 1)
    _save(out, out_json)
    print("DONE", out["total_seconds"], flush=True)


def _m(x):
    return round(float(np.mean(x)), 4) if len(x) else None


def _save(out, path):
    with open(path, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], *(sys.argv[3:4]))
