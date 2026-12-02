"""Release only the predeclared Claude-opening cohort (4–6) to the local later-period evaluator."""
import argparse
from itertools import combinations, product
import json
import os
from pathlib import Path
import sys

# Re-enter before NumPy/BLAS import if the user's terminal has different defaults.
THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS")
if __name__ == "__main__" and any(os.environ.get(k) != "1" for k in THREADS):
    os.execve(sys.executable, [sys.executable, "-B", "-u", "-m", __spec__.name, *sys.argv[1:]],
              {**os.environ, **dict.fromkeys(THREADS, "1")})

from llm_pipeline.stage3_search.evaluator import catalogue
from llm_pipeline.stage3_search.later import __main__ as later
from llm_pipeline.stage3_search.later import reporting, selection, study
from . import claude_three_runs as series
from . import followon, recovery, table

OUTPUT = Path("results/stage3/claude_opening_runs_4_6_heldout")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_search(root):
    folder = root / series.SERIES
    plan = recovery.read(folder / "cohort_plan.json")
    require(plan == series.cohort(), "Cohort differs from the predeclared four Claude-opening arms and repetitions 4–6")
    prereg = recovery.read(folder / "analysis_plan.json")
    require(all(prereg.get(k) == v for k, v in json.loads(json.dumps(series.SUMMARY_PLAN)).items()),
            "Recorded search design differs from the prespecified cohort")
    require(prereg.get("operator_sha256") == followon.file_digest(series.__file__) and prereg.get("evaluator") == table.VERSION,
            "Search operator or evaluator differs from its preregistered version")
    records = {}
    for block in plan["blocks"]:
        rep = block["replicate"]
        archive = root / block["directory"]
        freeze = recovery.read(archive / f"repetition_{rep:02d}_freeze.json")
        require(freeze["protocol_role"] == series.ROLE and freeze["offline"] is False
                and freeze["opening_source"] == "llm" and freeze["excluded_from_production"] is False,
                f"Incorrect live archive or study designation for repetition {rep}")
        records[rep] = {}
        for strategy in followon.STRATEGIES:
            directory = archive / strategy
            recovery.verify_pin(directory)
            records[rep][strategy] = recovery.read(directory / "result.json")
    expected = series.analyze(records)
    result = recovery.read(folder / "search_results.json")
    require(result["repetitions"] == list(series.REPS) and result["portfolios"] == expected,
            "Completed search analysis disagrees with the cohort")
    return plan


def verify_report(report, lock, stamp):
    require(report.get("selection_lock_sha256") == stamp and report.get("selection_evaluator_version") == lock["evaluator_version"]
            and report.get("reporting_contract") == lock["reporting_contract"]
            and report.get("data_kind") == "locked historical evaluation"
            and report.get("actual_bootstrap_draws") == study.BOOTSTRAP_DRAWS
            and report.get("primary_checkpoint") == 64, "Held-out report provenance differs from lock")
    keys = set()
    for field in ("selections", "references"):
        rows = report[field]
        require(len(rows) == len(lock[field]), f"Incomplete set of {field}")
        for original, annotated in zip(lock[field], rows, strict=True):
            require(all(annotated.get(k) == v for k, v in original.items() if k != "error"),
                    "Held-out result differs from its selection")
            strategy, cfg = original["strategy"], original["config"]
            key = None if cfg is None or original["score_millionths"] is None else catalogue.key(strategy, cfg)
            require(annotated["key"] == key, "Configuration linked to the wrong held-out result")
            if key is None:
                require(bool(annotated["error"]), "Missing search selection has no recorded reason")
                continue
            item = report["configurations"][key]
            require(item["configuration"] == cfg and item["strategy"] == strategy and item["error"] == annotated["error"]
                    and item["search_score_millionths"] == original["score_millionths"], "Changed financial selection")
            if key not in keys:
                require(tuple(r["month"] for r in item["search_rows"]) == reporting.SEARCH_MONTHS,
                        "Missing search months in replay")
                complete = tuple(r["month"] for r in item["rows"]) == reporting.MONTHS
                require(complete or (not item["rows"] and bool(item["error"])), "Incomplete later calendar")
                require(item["search_summary"] == reporting.summarize(item["search_rows"], period="search"),
                        "Replayed search summary differs from its monthly observations")
                require(item["later_summary"] == (reporting.summarize(item["rows"]) if complete else None),
                        "Later financial summary does not match its monthly observations")
                keys.add(key)
    require(set(report["configurations"]) == keys, "Missing or unrequested configuration in report")
    for strategy in followon.STRATEGIES:
        refs = [r["arm"] for r in lock["references"] if r["strategy"] == strategy]
        all_pairs = [*combinations(series.ARMS, 2), *product(series.ARMS, refs)]
        expected = {(r, c, a, b) for r in series.REPS for c in lock["checkpoints"] for a, b in all_pairs}
        uncertainty = report["uncertainty"][strategy]
        observed = [(r["replicate"], r["checkpoint"], r["left_arm"], r["right_arm"]) for r in uncertainty["contrasts"]]
        require(len(observed) == len(expected) and set(observed) == expected, "Incomplete paired held-out comparisons")
        complete = {key for key, item in report["configurations"].items() if item["strategy"] == strategy and item["rows"]}
        intervals = uncertainty["intervals"]
        if complete:
            require(intervals["draws"] == study.BOOTSTRAP_DRAWS and intervals["seed"] == study.BOOTSTRAP_SEED
                    and set(intervals["blocks"]) == {str(x) for x in reporting.BLOCK_LENGTHS}
                    and all(set(x["marginal"]) == complete for x in intervals["blocks"].values()),
                    "Missing bootstrap evidence for held-out settings")
        else:
            require(intervals is None, "Unexpected bootstrap estimates without complete series")



def show(report):
    scores = {}
    label = dict(zip(series.ARMS, series.NAMES, strict=True))
    primary = [r for r in report["selections"] if r["checkpoint"] == 64]
    for strategy in followon.STRATEGIES:
        print(f"\n{strategy.title()} — trial-64 winners on the 80 held-out months")
        print("Run  Method                              Search Sharpe       Later Sharpe")
        for row in [*primary, *report["references"]]:
            if row["strategy"] != strategy:
                continue
            metrics = report["configurations"].get(row["key"], {}).get("later_summary")
            later_sharpe = metrics["net"]["sharpe"] if metrics is not None else None
            score = row["score_millionths"]
            display = "undefined" if score is None else f"{score / 1e6:.6f}"
            value = f"{later_sharpe:.6f}" if later_sharpe is not None else str(row["error"] or "undefined")
            arm = row["arm"]
            rep = row.get("replicate")
            print(f"{str(rep or 'ref'):>3}  {label.get(arm, arm):<31} {display:>12}       {value:>12}")
            scores[(strategy, rep, arm)] = later_sharpe
        for a, b in (("financial", "scalar"), ("scalar", "tpe_llm_start")):
            differences = []
            for rep in series.REPS:
                left, right = scores[(strategy, rep, a)], scores[(strategy, rep, b)]
                differences.append(None if left is None or right is None else left - right)
            values = [v for v in differences if v is not None]
            by_rep = ", ".join("undefined" if v is None else f"{v:+.6f}" for v in differences)
            avg = f"{sum(values)/len(values):+.6f}" if values else "undefined"
            print(f"{label[a]} minus {label[b]} in runs 4, 5, 6: {by_rep}; mean {avg} ({len(values)} pairs)")


def release(root):
    batch = root / series.SERIES
    # An early invocation reads no later data and creates no output or lock.
    if not (batch / "search_results.json").is_file():
        raise ValueError("Searches 4–6 have not all finished with a verified search_results.json. Try again once the batch ends.")
    with followon.repetition_lock(batch):
        plan = check_search(root)
        later.check_threads()
        dest = root / OUTPUT
        dest.mkdir(parents=True, exist_ok=True)
        pin = batch / "heldout_selection_receipt.json"
        accepted = batch / "heldout_report_receipt.json"
        locked_file = dest / "selection_lock.json"
        final = dest / "heldout_report.json"
        pending = dest / "completed_report_pending_verification.json"
        require(not final.exists() or (accepted.is_file() and pin.is_file()), "An unbound final report already exists")
        require(not pin.exists() or locked_file.is_file(), "Archived digest exists but its original lock is missing")
        print("Checking all 1,536 charged trial records and freezing the winning settings from the search period.", flush=True)
        locked = selection.build_lock(root, plan, table.open_table(root))
        stamp = selection.write_lock(locked_file, locked)
        receipt = {"selection_lock_sha256": stamp, "scope": "Claude opening only, repetitions 4–6, spread and tangency",
                   "search_files_sha256": {n: followon.file_digest(batch / n)
                                          for n in ("analysis_plan.json", "cohort_plan.json", "search_results.json")}}
        recovery.record(pin, receipt)
        stamp = recovery.read(pin)["selection_lock_sha256"]
        lock = selection.read_lock(locked_file, stamp)
        print(f"Selection SHA-256 {stamp}\nIndependent receipt: {pin}", flush=True)
        if not final.exists() and not pending.exists():
            require(not accepted.exists(), "A previously verified report is missing from both output locations")
            print("Evaluating locked selections locally. No model calls.", flush=True)
            later.evaluate_locked(root, locked_file, stamp, pending)
        active = final if final.exists() else pending
        report = recovery.read(active)
        verify_report(report, lock, stamp)
        recovery.record(accepted, {"selection_lock_sha256": stamp, "report_sha256": followon.file_digest(active)})
        if not final.exists():
            os.link(pending, final)
            recovery.sync_dir(dest)
        if pending.exists():
            require(os.path.samefile(pending, final), "Unexpected second candidate report; preserve for inspection")
            pending.unlink()
            recovery.sync_dir(dest)
        show(report)
        print(f"\nComplete held-out report: {final}\nReport receipt: {accepted}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evaluate", action="store_true", required=True,
                   help="Lock this completed cohort and explicitly disclose the real held-out outcomes.")
    p.parse_args(argv)
    try:
        release(Path(__file__).resolve().parents[3])
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        p.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
