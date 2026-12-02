"""Lock completed optimizer searches, then evaluate their selected settings in a separate run."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import sys
import tempfile

from llm_pipeline.stage3_search.evaluator import config as C
from llm_pipeline.stage3_search.feedback_pilot import table
from . import engine, selection, study


def check_threads():
    """Use the single-thread numerical environment of the released financial evaluator."""
    fields = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS")
    if any(os.environ.get(name) != "1" for name in fields):
        raise ValueError(f"Set {' '.join(fields)} to 1 before starting Python")
    from threadpoolctl import threadpool_info
    for pool in threadpool_info():
        if pool.get("num_threads") and pool["num_threads"] != 1:
            raise ValueError(f"Numerical library {pool.get('prefix')} reports {pool['num_threads']} threads")


def write_report(destination, report):
    """Publish complete JSON atomically. A failed or concurrent writer cannot replace a report."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", dir=destination.parent, delete=False,
                                         encoding="utf-8") as output:
            temporary = Path(output.name)
            json.dump(report, output, allow_nan=False, separators=(",", ":"))
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        os.link(temporary, destination)
        parent_fd = os.open(destination.parent, os.O_RDONLY)
        try:
            os.fsync(parent_fd)
        finally:
            os.close(parent_fd)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def evaluate_locked(project, lock_file, digest, destination):
    if Path(destination).exists():
        raise FileExistsError(f"The report destination already exists: {destination}")
    locked = selection.read_lock(lock_file, digest)
    if locked["evaluator_version"] != table.VERSION:
        raise ValueError("Selection lock is for a different search table")
    check_threads()
    search = table.open_table(project)
    if selection.build_lock(project, locked["plan"], search) != locked:
        raise ValueError("Search evidence differs from the pinned selection lock")
    search_files = {key: search.panel.fingerprint[key] for key in ("ranked_sha256", "unranked_sha256")}
    del search
    panel = engine.load_later_panel(project)
    if any(panel.fingerprint.get(key) != digest_value for key, digest_value in search_files.items()):
        raise ValueError("Prepared inputs differ from the verified search-period source files")
    report = study.evaluate_selections(panel, locked)
    report["selection_lock_sha256"] = digest
    write_report(destination, report)


def selection_csv(report, stream):
    """One row per retained selection or reference. Blank cells designate undefined measures."""
    writer = csv.writer(stream)
    writer.writerow(("portfolio", "replicate", "block", "method", "checkpoint", "selected_trial",
                     "search_selection_net_sharpe_6dp", "search_net_sharpe", "later_net_sharpe",
                     "later_annual_net_mean", "later_annual_net_volatility",
                     "later_annual_cost", "later_mean_turnover", "later_max_drawdown", "error", "configuration"))
    for row in report["selections"] + report["references"]:
        financial = report["configurations"].get(row["key"], {})
        metrics = financial.get("later_summary") or {}
        search_metrics = financial.get("search_summary", {}).get("net", {})
        net = metrics.get("net", {})
        score = row["score_millionths"]
        writer.writerow((row["strategy"], row.get("replicate"), row.get("block"), row["arm"],
                         row.get("checkpoint"), row.get("winner_trial"),
                         score / 1_000_000 if score is not None else None, search_metrics.get("sharpe"),
                         net.get("sharpe"), net.get("annual_mean"),
                         net.get("annual_volatility"), metrics.get("annual_cost_per_dollar"),
                         metrics.get("mean_monthly_turnover"), metrics.get("maximum_additive_drawdown", {}).get("depth"),
                         row["error"], row["key"]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    freeze = sub.add_parser("lock", help="Freeze a complete plan using the released search table and archived trials.")
    freeze.add_argument("--plan", type=Path, required=True)
    freeze.add_argument("--out", type=Path, required=True)
    evaluate = sub.add_parser("evaluate", help="Evaluate a previously locked plan using real later-period data.")
    evaluate.add_argument("--lock", type=Path, required=True)
    evaluate.add_argument("--sha256", required=True, help="Digest independently retained when the study was locked.")
    evaluate.add_argument("--out", required=True, type=Path)
    summary = sub.add_parser("summary", help="Print a selection-level CSV from an existing report.")
    summary.add_argument("report", type=Path)
    args = parser.parse_args(argv)
    if args.action == "lock":
        check_threads()
        plan = json.loads(args.plan.read_bytes())
        locked = selection.build_lock(C.ROOT, plan, table.open_table(C.ROOT))
        print(selection.write_lock(args.out, locked))
    elif args.action == "evaluate":
        evaluate_locked(C.ROOT, args.lock, args.sha256, args.out)
        print(f"Wrote {args.out}")
    else:
        selection_csv(json.loads(args.report.read_bytes()), sys.stdout)


if __name__ == "__main__":
    main()
