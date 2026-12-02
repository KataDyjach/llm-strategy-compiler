"""Evaluate six completed Claude openings, keeping their original study roles and outputs."""
import argparse
from functools import lru_cache
import json
import os
from pathlib import Path
import sys

THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS")
if __name__ == "__main__" and any(os.environ.get(k) != "1" for k in THREADS):
    os.execve(sys.executable, [sys.executable, "-B", "-u", "-m", __spec__.name, *sys.argv[1:]],
              {**os.environ, **dict.fromkeys(THREADS, "1")})

from llm_pipeline.stage3_search.evaluator import catalogue, config as C, search
from llm_pipeline.stage3_search.feedback_pilot import claude_three_heldout as primary
from llm_pipeline.stage3_search.feedback_pilot import claude_three_runs as series
from llm_pipeline.stage3_search.feedback_pilot import followon, recovery, table
from llm_pipeline.stage3_search.later import __main__ as cli
from llm_pipeline.stage3_search.later import engine, selection, study

OUTPUT = Path("results/stage3/claude_opening_runs_1_6_heldout")
EARLY = {1: Path("results/stage3/financial_feedback_cost_pilot_20261127"),
         **{r: Path(f"results/stage3/feedback_live_journaled_20261128/rep_{r:03d}/llm") for r in (2, 3)}}
# Hash of the ordered file-name and digest list for the original freeze, both manifests,
# opening search records, result summaries and all eight arm search records of each repetition.
SOURCE_DIGESTS = {
    1: "3613e9ade253ba0c415e34af04791ac5e9e390eb78b88abf83e3d461d1c0982b",
    2: "c84342573042b9849d5e170147c3f8b11f444f399fa886d7af40caf7a666a54c",
    3: "07007a6e4d18526e8e712c7773ce62a9f287ca9ba9fa90ae7ca18d465d855f9f",
}
require = primary.require


def read_original(root, rep):
    folder = root / EARLY[rep]
    freeze_name = f"repetition_{rep:02d}_freeze.json"
    names = [freeze_name] + [f"{s}/{name}.json" for s in selection.STRATEGIES
                             for name in ("manifest", "opening", "result", *series.ARMS)]
    data = {name: (folder / name).read_bytes() for name in names}
    digests = {name: selection.digest(raw) for name, raw in data.items()}
    signature = selection.digest("".join(f"{name} {h}\n" for name, h in digests.items()).encode())
    require(signature == SOURCE_DIGESTS[rep], f"Historical search archive changed for repetition {rep}")
    return {name: json.loads(raw) for name, raw in data.items()}, digests, freeze_name


def historical_selections(root, evaluator):
    """Audit every historical trial and record the earliest finite maximum at trial 64."""
    require(evaluator.read_only and evaluator.version == table.VERSION, "Expected the signed read-only search table")
    domain = catalogue.domain()

    @lru_cache(None)
    def score(strategy, key):
        return evaluator(strategy, json.loads(key))

    all_rows, all_roles = [], {}
    for rep in EARLY:
        docs, digests, freeze_name = read_original(root, rep)
        freeze = docs[freeze_name]
        role = freeze["protocol_role"]
        block = freeze["block_id"]
        expected_exclusion = rep > 1
        require(role == ("internal pilot" if rep == 1 else "separate-pilot") and freeze["repetition"] == rep
                and freeze["table_version"] == evaluator.version and freeze["later_period"] == "sealed"
                and (freeze.get("shared_opening") == "Claude" if rep == 1 else freeze["opening_source"] == "llm"),
                f"Wrong historical scope for repetition {rep}")
        all_roles[str(rep)] = {"original_role": role, "original_excluded_from_production": expected_exclusion,
                               "analysis_role": "descriptive", "archive": str(EARLY[rep]),
                               "original_archive_digest": SOURCE_DIGESTS[rep]}
        for strategy in selection.STRATEGIES:
            manifest = docs[f"{strategy}/manifest.json"]
            require(digests[f"{strategy}/manifest.json"] == freeze["portfolio_manifest_sha256"][strategy]
                    and manifest["strategy"] == strategy and manifest["block"] == block and manifest["seed"] == freeze["master_seed"]
                    and manifest["evaluator"] == evaluator.version and manifest["repetition"] == rep
                    and manifest["purpose"] == role and manifest["excluded_from_production"] is expected_exclusion,
                    "Historical manifest identity differs from its freeze")
            all_roles[str(rep)]["prompt_version"] = manifest.get("prompt_version", "original 27 November prompt")
            opening = docs[f"{strategy}/opening.json"]
            prefix = opening["rows"]
            result = docs[f"{strategy}/result.json"]
            require(len(prefix) == result["opening_trials"] and search.finite(prefix) == result["opening_finite"] == 8
                    and opening["digest"] == search.opening_digest(prefix) == result["opening_digest"]
                    and set(result["arms"]) == set(series.ARMS) and result["repetition"] == rep
                    and result["purpose"] == role and result["excluded_from_production"] is expected_exclusion,
                    "Historical result or opening identity differs from its freeze")
            for arm in series.ARMS:
                doc = docs[f"{strategy}/{arm}.json"]
                rows = doc["rows"]
                require(len(rows) == 64 and doc["opening_digest"] == opening["digest"]
                        and doc.get("opening_id") == opening.get("opening_id")
                        and search.opening_digest(rows[:len(prefix)]) == opening["digest"], "Unrelated opening or incomplete trial ledger")
                for i, row in enumerate(rows, 1):
                    cfg, error = domain.read_proposal(strategy, row["proposal"])
                    observed = (None, error) if cfg is None else score(strategy, json.dumps(cfg, sort_keys=True))
                    require(row["slot"] == i and row["phase"] == ("opening" if i <= len(prefix) else "continuation")
                            and row["config"] == cfg and observed == (row["score_millionths"], row["error"]),
                            f"Historical trial differs from its objective or identity: {rep}/{strategy}/{arm}/{i}")
                summary = search.summary(rows)
                require(json.loads(json.dumps(summary)) == result["arms"][arm], "Historical arm summary changed")
                winner = summary["incumbents"][64]
                all_rows.append({"strategy": strategy, "replicate": rep, "block": block, "arm": arm,
                                 "checkpoint": 64, "winner_trial": winner["slot"] if winner else None,
                                 "config": winner["config"] if winner else None,
                                 "score_millionths": winner["score_millionths"] if winner else None})
    return all_rows, all_roles


def build(root):
    plan = primary.check_search(root)
    evaluator = table.open_table(root)
    prospective = selection.build_lock(root, plan, evaluator)
    observations, roles = historical_selections(root, evaluator)
    snapshot = {"schema": "six-claude-opening-selections/v1", "periods": selection.PERIODS,
                "prospective_lock_sha256": selection.digest(selection.encoded(prospective)),
                "selection_evaluator_version": evaluator.version,
                "reporting_contract": prospective["reporting_contract"], "historical_roles": roles,
                "historical_trial_64_selections": observations, "references": prospective["references"],
                "prepared_search_inputs": {k: evaluator.panel.fingerprint[k] for k in ("ranked_sha256", "unranked_sha256")},
                "operator_sha256": C.sha256_file(__file__)}
    return snapshot, prospective


def audit_primary(root, snapshot):
    path = root / primary.OUTPUT / "heldout_report.json"
    receipt = recovery.read(root / series.SERIES / "heldout_report_receipt.json")
    require(receipt == {"selection_lock_sha256": snapshot["prospective_lock_sha256"],
                        "report_sha256": C.sha256_file(path)}, "Prospective held-out report receipt mismatch")
    return recovery.read(path)


def verified_rows(report, selected, references):
    """Verify all requested endpoints and replayed monthly financial summaries before indexing results."""
    require(report["data_kind"] == "locked historical evaluation" and report["actual_bootstrap_draws"] == study.BOOTSTRAP_DRAWS
            and report["reporting_contract"] == study.reporting_contract() and report["selection_evaluator_version"] == table.VERSION,
            "Unexpected financial report identity")
    result = [r for r in report["selections"] if r["checkpoint"] == 64]
    require(len(result) == len(selected) and len(report["references"]) == len(references), "Incomplete financial report")
    rows = []
    for locked, row in zip(selected + references, result + report["references"], strict=True):
        require(all(row[k] == v for k, v in locked.items() if k != "error"), "Different selection in financial report")
        key = None if locked["score_millionths"] is None else catalogue.key(row["strategy"], row["config"])
        require(row["key"] == key, "Result linked to wrong configuration")
        if key is None:
            require(row["error"], "Missing selection lacks a reason")
            later_score = None
        else:
            item = report["configurations"][key]
            require(item["error"] == row["error"] and item["search_score_millionths"] == locked["score_millionths"]
                    and item["strategy"] == row["strategy"] and item["configuration"] == row["config"]
                    and tuple(r["month"] for r in item["search_rows"]) == primary.reporting.SEARCH_MONTHS
                    and item["search_summary"] == primary.reporting.summarize(item["search_rows"], period="search"),
                    "Search replay does not match selection")
            if not item["rows"]:
                require(bool(item["error"]) and item["later_summary"] is None, "Empty later result without failure")
                later_score = None
            else:
                require(tuple(r["month"] for r in item["rows"]) == primary.reporting.MONTHS
                        and item["later_summary"] == primary.reporting.summarize(item["rows"]), "Incorrect later calendar or summary")
                later_score = item["later_summary"]["net"]["sharpe"]
        if "replicate" in row:
            rows.append({**locked, "later_net_sharpe": later_score, "later_error": row["error"]})
    return rows


def release(root):
    dest = root / OUTPUT
    with followon.repetition_lock(dest):
        with followon.repetition_lock(root / series.SERIES):
            cli.check_threads()
            snapshot, prospective = build(root)
            lock_path = dest / "all_six_selection_lock.json"
            pin = dest / "all_six_selection_receipt.json"
            require(not pin.exists() or lock_path.is_file(), "Combined pre-release lock disappeared")
            if not lock_path.exists():
                snapshot["prior_native_release"] = (root / series.SERIES / "heldout_report_receipt.json").exists()
            else:
                snapshot["prior_native_release"] = recovery.read(lock_path)["prior_native_release"]
            recovery.record(lock_path, snapshot)
            digest = C.sha256_file(lock_path)
            recovery.record(pin, {"sha256": digest})
        print(f"All 48 trial-64 selections are fixed. Combined selection SHA-256 {digest}", flush=True)
        # The original operator publishes its normal files and verifies an existing report on retry.
        primary.release(root)
        native = audit_primary(root, snapshot)
        endpoints = verified_rows(native, [r for r in prospective["selections"] if r["checkpoint"] == 64],
                                  snapshot["references"])
        for row in endpoints:
            row["analysis_role"] = "prospectively specified, Claude opening"
        del native
        panel = None
        for rep in EARLY:
            expected = [r for r in snapshot["historical_trial_64_selections"] if r["replicate"] == rep]
            path = dest / f"rep_{rep:03d}_descriptive.json"
            report_pin = dest / f"rep_{rep:03d}_report_receipt.json"
            require(not report_pin.exists() or path.exists(), "A previously released historical report is missing")
            if not path.exists():
                for old in EARLY:
                    read_original(root, old)
                if panel is None:
                    panel = engine.load_later_panel(root)
                    require(all(panel.fingerprint[k] == h for k, h in snapshot["prepared_search_inputs"].items()),
                            "Later replay uses different prepared financial files")
                print(f"Evaluating repetition {rep} with its original study designation.", flush=True)
                report = study.evaluate_selections(panel, {"selections": expected, "references": snapshot["references"],
                                                            "evaluator_version": table.VERSION})
                report.update(six_run_selection_sha256=digest, study_designation=snapshot["historical_roles"][str(rep)])
                verified_rows(report, expected, snapshot["references"])
                cli.write_report(path, report)
            else:
                report = recovery.read(path)
            require(report["six_run_selection_sha256"] == digest
                    and report["study_designation"] == snapshot["historical_roles"][str(rep)], "Historical report belongs to another release")
            rows = verified_rows(report, expected, snapshot["references"])
            recovery.record(report_pin, {"selection_sha256": digest, "report_sha256": C.sha256_file(path)})
            for row in rows:
                row["analysis_role"] = snapshot["historical_roles"][str(rep)]["original_role"] + ", descriptive"
            endpoints.extend(rows)
        require(len(endpoints) == len({(r["replicate"], r["strategy"], r["arm"]) for r in endpoints}) == 48,
                "Incomplete or duplicate trial-64 endpoints")
        endpoints.sort(key=lambda r: (r["replicate"], selection.STRATEGIES.index(r["strategy"]), series.ARMS.index(r["arm"])))
        index = dest / "all_six_results.json"
        recovery.record(index, {"selection_sha256": digest, "historical_roles": snapshot["historical_roles"],
                                "primary_report": str(primary.OUTPUT / "heldout_report.json"), "trial_64_results": endpoints})
        print("\nRun  Portfolio  Continuation          Search Sharpe  Later Sharpe")
        for r in endpoints:
            search_value = r["score_millionths"]
            later_value = r["later_net_sharpe"]
            print(f"{r['replicate']:>3}  {r['strategy']:<8}   {r['arm']:<18}  "
                  f"{(f'{search_value / 1e6:.6f}' if search_value is not None else 'undefined'):>12}  "
                  f"{(f'{later_value:.6f}' if later_value is not None else str(r['later_error'] or 'undefined')):>12}")
        print(f"\nVerified 48 method selections. Separate cohorts and all settings: {index}")
        return index


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Verify all six search archives without reading later returns.")
    mode.add_argument("--evaluate", action="store_true", help="Lock all selections and release the later-period financial results.")
    args = parser.parse_args(argv)
    try:
        if args.check:
            cli.check_threads()
            snapshot, prospective = build(C.ROOT)
            print(f"Ready: {len(snapshot['historical_trial_64_selections'])} historical and "
                  f"{sum(r['checkpoint'] == 64 for r in prospective['selections'])} prospective trial-64 selections. "
                  "All 3,072 search trial records verified. No later returns loaded.")
        else:
            release(C.ROOT)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
