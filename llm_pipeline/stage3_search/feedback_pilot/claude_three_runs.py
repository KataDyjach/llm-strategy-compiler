"""Run the three predeclared Claude-opening repetitions and summarize their search trajectories."""
import argparse
import json
import os
from pathlib import Path
from statistics import median
import tempfile

from llm_pipeline.stage3_search.evaluator import search
from . import followon, followon_live, recoverable_live, recovery, table
from .run import require_same

REPS = (4, 5, 6)
ARMS = ("random_llm_start", "tpe_llm_start", "scalar", "financial")
NAMES = ("Random", "TPE", "Sharpe-only Claude", "Expanded Claude")
SERIES = Path("results/stage3/claude_opening_runs_4_6")
CAP_USD = 10
ROLE = "confirmatory"  # Archive eligibility. The analysis below is descriptive and conditional on Claude openings.
SUMMARY_PLAN = {
    "repetitions": REPS, "portfolios": followon.STRATEGIES, "opening": "llm", "arms": ARMS, "role": ROLE,
    "estimand": "Best finite search-period net Sharpe through trial 64 within each shared Claude opening and portfolio.",
    "contrasts": ["financial minus scalar", "scalar minus TPE"],
    "analysis": "Include every declared repetition. Report each paired difference, mean, median, wins, ties and losses. "
                "The protocol's equally weighted two-opening contrast also requires independent random-opening runs.",
    "failed_searches": "Retain all arms and report missing endpoints and available-pair denominators.",
    "budget_usd_per_repetition": CAP_USD, "budget_usd_series": CAP_USD * len(REPS),
    "max_trials_per_arm": search.CAP, "finite_opening_target": search.START, "later_months": "sealed",
}


def block(rep):
    return Path(f"rep_{rep:03d}") / "llm"


def cohort():
    return {"arms": list(ARMS), "blocks": [
        {"block": f"rep_{r:03d}_llm", "replicate": r, "directory": str(recoverable_live.LIVE_ARCHIVE / block(r))}
        for r in REPS]}


def preflight(root, evaluator):
    archive = root / recoverable_live.LIVE_ARCHIVE
    if tuple(sum(followon.ARMS["llm"], ())) != ARMS:
        raise RuntimeError("Claude-opening arm allocation has changed")
    if evaluator.version != table.VERSION:
        raise RuntimeError("Use the released Mac evaluator")
    baseline = archive / block(3)
    shared = ("anthropic", "arms", "cap", "evaluator", "max_tokens", "model", "optuna", "prices",
              "prompt_sources", "prompt_version", "sources", "thinking")
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        followon.freeze_repetition(scratch, REPS[0], "llm", evaluator, CAP_USD, ROLE)
        for s in followon.STRATEGIES:
            recovery.verify_pin(baseline / s)
            original = recovery.read(baseline / s / "manifest.json")
            current = recovery.read(scratch / s / "manifest.json")
            if any(original[k] != current[k] for k in shared):
                raise RuntimeError(f"The {s} source, model, prompt or environment has changed since repetition 3")
    for rep in REPS:
        previous = root / followon_live.LIVE_ARCHIVE / block(rep)
        if previous.is_dir() and any(previous.iterdir()):
            raise RuntimeError(f"Earlier launcher already used {previous}")
        location = archive / block(rep)
        plan_recorded = (root / SERIES / "analysis_plan.json").is_file()
        if not plan_recorded and location.exists() and any(location.iterdir()):
            raise RuntimeError(f"Already-started run found before the prospective plan: {location}")
    return followon.file_digest(baseline / "repetition_03_freeze.json")


def analyze(records):
    """Summarize all 24 endpoints, retaining an empty endpoint if every trial failed."""
    report = {}
    for strategy in followon.STRATEGIES:
        endpoints = []
        comparisons = {"financial_minus_scalar": [], "scalar_minus_tpe": []}
        for rep in REPS:
            result = records[rep][strategy]
            if result["repetition"] != rep or set(result["arms"]) != set(ARMS):
                raise RuntimeError(f"Unexpected endpoints for repetition {rep}, {strategy}")
            best = {}
            for arm, name in zip(ARMS, NAMES, strict=True):
                arm_result = result["arms"][arm]
                if arm_result["slots"] != search.CAP:
                    raise RuntimeError(f"Incomplete {strategy} {arm} repetition {rep}")
                item = arm_result["incumbents"][str(search.CAP)]
                endpoint = item["score_millionths"] if item is not None else None
                best[arm] = endpoint
                endpoints.append({"repetition": rep, "arm": arm, "label": name, "best_millionths": endpoint,
                                  "first_trial": item["slot"] if item else None,
                                  "configuration": item["config"] if item else None})
            for key, a, b in (("financial_minus_scalar", "financial", "scalar"), ("scalar_minus_tpe", "scalar", "tpe_llm_start")):
                difference = None if best[a] is None or best[b] is None else best[a] - best[b]
                comparisons[key].append(difference)
        summaries = {}
        for name, series in comparisons.items():
            finite = [v for v in series if v is not None]
            summaries[name] = {
                "differences_millionths_in_repetition_order": series, "pairs_with_scores": len(finite),
                "mean_difference": sum(finite) / (len(finite) * 1e6) if finite else None,
                "median_difference": median(finite) / 1e6 if finite else None,
                "wins": sum(x > 0 for x in finite), "ties": finite.count(0), "losses": sum(x < 0 for x in finite)}
        report[strategy] = {"endpoints": endpoints, "paired_contrasts": summaries}
    return report


def print_results(report):
    for strategy, result in report.items():
        print(f"\n{strategy.title()}  |  run  |  method  |  best net Sharpe  |  first trial")
        for row in result["endpoints"]:
            value = row["best_millionths"]
            score = "undefined" if value is None else f"{value/1e6:.6f}"
            print(f"{row['repetition']:>3}  {row['label']:<20} {score:>12}  {row['first_trial']}")
        for name, row in result["paired_contrasts"].items():
            print(f"{name}: {row['wins']} wins, {row['ties']} ties, {row['losses']} losses; "
                  f"mean difference {row['mean_difference']}, median {row['median_difference']}")


def stop(root):
    plan_dir = root / SERIES
    if not (plan_dir / "analysis_plan.json").is_file():
        raise ValueError("The series has no recorded launch plan")
    (plan_dir / "STOP").touch()
    for rep in REPS:
        folder = root / recoverable_live.LIVE_ARCHIVE / block(rep)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "STOP").touch()
    print("Graceful stop requested. The active request can finish.")


def run_series(root, evaluator, *, resume=False):
    batch = root / SERIES
    archive = root / recoverable_live.LIVE_ARCHIVE
    with followon.repetition_lock(batch):
        parent_digest = preflight(root, evaluator)
        prereg = {**SUMMARY_PLAN, "source_repetition_3_freeze": parent_digest,
                  "operator_sha256": followon.file_digest(__file__), "evaluator": evaluator.version}
        require_same(batch / "analysis_plan.json", prereg)
        require_same(batch / "cohort_plan.json", cohort())
        if resume:
            for marker in [batch / "STOP", *((archive / block(i) / "STOP") for i in REPS)]:
                marker.unlink(missing_ok=True)
        records = {}
        for rep in REPS:
            if (batch / "STOP").exists():
                raise SystemExit("Series STOP present. Resume only when intended.")
            folder = archive / block(rep)
            print(f"Starting or resuming Claude-opening repetition {rep} of {REPS}, both portfolios. "
                  f"Cap USD {CAP_USD} per repetition.", flush=True)
            followon._run_repetition(archive, rep, "llm", evaluator,
                                     lambda s: recoverable_live.pinned_adapter(folder, s), CAP_USD, ROLE)
            records[rep] = {s: recovery.read(folder / s / "result.json") for s in followon.STRATEGIES}
            for s, result in records[rep].items():
                recovery.verify_pin(folder / s)
                if result["purpose"] != ROLE or result["excluded_from_production"] or set(result["arms"]) != set(ARMS):
                    raise RuntimeError(f"Unexpected study role or arm allocation for {folder / s}")
                print(f"{s}: {result['external_model_calls']} API responses, USD {result['api_usage']['usd']:.6f}", flush=True)
        report = analyze(records)
        total = sum(records[r][s]["api_usage"]["usd"] for r in REPS for s in followon.STRATEGIES)
        require_same(batch / "search_results.json", {"repetitions": REPS, "estimated_usd": round(total, 6),
                                                      "portfolios": report})
        print_results(report)
        print(f"\nAll three repetitions complete. Recorded API cost USD {total:.6f}.")
        print(f"Results: {batch / 'search_results.json'}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--paid", action="store_true", help="Launch actual repetitions 4–6, up to USD 30 overall.")
    group.add_argument("--check", action="store_true", help="Check current sources and archives without calling Claude.")
    group.add_argument("--stop", action="store_true", help="Request a graceful stop before the next paid call.")
    parser.add_argument("--resume-after-stop", action="store_true", help="Clear the three stop markers and resume with --paid.")
    args = parser.parse_args(argv)
    if args.resume_after_stop and not args.paid:
        parser.error("--resume-after-stop requires --paid")
    root = Path(__file__).resolve().parents[3]
    if args.stop:
        stop(root)
        return
    if args.paid and not os.environ.get("ANTHROPIC_API_KEY"):
        parser.error("ANTHROPIC_API_KEY is missing in this terminal")
    evaluator = table.open_table(root)
    if args.check:
        preflight(root, evaluator)
        print("Ready. Four Claude-opening arms, repetitions 4–6, both portfolios, USD 10 cap per repetition. No API calls.")
        return
    run_series(root, evaluator, resume=args.resume_after_stop)


if __name__ == "__main__":
    main()
