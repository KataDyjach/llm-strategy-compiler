"""Evaluate the pre-recorded random-opening selections after the Claude-opening release."""
import argparse
import json
import os
from pathlib import Path
import sys

THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS")
if __name__ == "__main__" and any(os.environ.get(k) != "1" for k in THREADS):
    os.execve(sys.executable, [sys.executable, "-B", "-u", "-m", __spec__.name, *sys.argv[1:]],
              {**os.environ, **dict.fromkeys(THREADS, "1")})

from llm_pipeline.stage3_search.evaluator import catalogue, config as C
from llm_pipeline.stage3_search.feedback_pilot import claude_three_runs, followon, table
from llm_pipeline.stage3_search.later import __main__ as cli
from llm_pipeline.stage3_search.later import engine, selection, study

RESULTS = Path("results/stage3")
SNAPSHOT = RESULTS / "heldout_planning_20261130/random_opening_rep002_search_selections_2026-11-30.json"
SNAPSHOT_SHA256 = "d505d63ca12771f2025a90db369fa4297deba0f51398ce818bb3169bde0ab81a"
FIRST = RESULTS / "claude_opening_runs_4_6_heldout"
OUTPUT = RESULTS / "random_opening_rep002_descriptive_heldout/heldout_report.json"
ARMS = ("random", "tpe_random_start", "scalar", "financial")
ORIGINAL = RESULTS / "feedback_live_journaled_20261128/rep_002/random"
EXTENSION = RESULTS / "random_financial_live_20261130/rep_002/random"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def first_release(root):
    """Verify the first release through its receipts without inspecting its outcomes."""
    batch = root / claude_three_runs.SERIES
    receipt_path = batch / "heldout_report_receipt.json"
    if not receipt_path.is_file():
        raise ValueError("The verified Claude-opening held-out report for repetitions 4–6 must be published first.")
    receipt = json.loads(receipt_path.read_bytes())
    pin = json.loads((batch / "heldout_selection_receipt.json").read_bytes())
    stamp = receipt["selection_lock_sha256"]
    require(pin["selection_lock_sha256"] == stamp, "First-release receipts disagree")
    report = root / FIRST / "heldout_report.json"
    require(C.sha256_file(report) == receipt["report_sha256"], "First-release report checksum differs from its receipt")
    lock = selection.read_lock(root / FIRST / "selection_lock.json", stamp)
    require(lock["plan"] == claude_three_runs.cohort() and lock["evaluator_version"] == table.VERSION,
            "First release used a different cohort or evaluator")
    return lock["references"], receipt


def read_snapshot(root):
    data = (root / SNAPSHOT).read_bytes()
    require(selection.digest(data) == SNAPSHOT_SHA256, "Random-opening snapshot checksum mismatch")
    snapshot = json.loads(data)
    require(snapshot["table_version"] == table.VERSION and snapshot["table_portfolio_sha256"] == table.PORTFOLIO_DIGESTS,
            "Snapshot does not match the released search table")
    # Paths below come only from the independently pinned search-period snapshot.
    for name, expected in snapshot["source_sha256"].items():
        require(C.sha256_file(root / name) == expected, f"Changed search evidence: {name}")
    return snapshot


def selected_rows(root, snapshot, evaluator, references):
    require(evaluator.version == table.VERSION and evaluator.read_only is True, "Expected the read-only released evaluator")
    expected = [(s, a) for s in selection.STRATEGIES for a in ARMS]
    require([(r["portfolio"], r["arm"]) for r in snapshot["selections"]] == expected,
            "Expected four trial-64 selections per portfolio")
    checked, winners = {}, []
    for saved in snapshot["selections"]:
        strategy, arm = saved["portfolio"], saved["arm"]
        folder = EXTENSION if arm == "financial" else ORIGINAL
        ledger_path = folder / strategy / f"{arm}.json"
        raw = (root / ledger_path).read_bytes()
        require(selection.digest(raw) == snapshot["source_sha256"][str(ledger_path)], "Ledger changed after verification")
        ledger = json.loads(raw)
        history = ledger["rows"]
        require(ledger["opening_digest"] == snapshot["opening_ids"][strategy]["digest"]
                and [row["slot"] for row in history] == list(range(1, 65)), "Inconsistent shared opening or trials")
        for row in history:
            # All 512 observations in this specific frozen cohort had finite scores.
            config = catalogue.canonical(strategy, row["proposal"])
            require(config == row["config"] and type(row["score_millionths"]) is int and row["error"] is None,
                    "Unexpected configuration or nonfinite score in frozen ledger")
            key = (strategy, catalogue.key(strategy, config))
            if key not in checked:
                checked[key] = evaluator(strategy, config)
            require(checked[key] == (row["score_millionths"], None), "Archived trial differs from released search score")
        best = max(history, key=lambda row: row["score_millionths"])
        require((best["slot"], best["config"], best["score_millionths"]) ==
                (saved["first_trial"], saved["configuration"], saved["net_sharpe_millionths"]),
                "Trial-64 winner differs from the pinned search snapshot")
        winners.append(dict(strategy=strategy, arm=arm, replicate=2, block="rep_002_random", checkpoint=64,
                            winner_trial=best["slot"], config=best["config"], score_millionths=best["score_millionths"]))
    for row in references:
        require(evaluator(row["strategy"], row["config"]) == (row["score_millionths"], row["error"]),
                "First-release reference differs from its released search score")
    return winners


def release(root):
    dest = root / OUTPUT
    if dest.exists():
        raise FileExistsError(f"The separate descriptive report already exists at {dest}")
    references, first_receipt = first_release(root)
    snapshot = read_snapshot(root)
    with followon.repetition_lock(dest.parent):
        if dest.exists():
            raise FileExistsError(f"The separate descriptive report already exists at {dest}")
        cli.check_threads()
        search = table.open_table(root)
        rows = selected_rows(root, snapshot, search, references)
        expected = {k: search.panel.fingerprint[k] for k in ("ranked_sha256", "unranked_sha256")}
        del search
        panel = engine.load_later_panel(root)
        require(all(panel.fingerprint.get(k) == v for k, v in expected.items()),
                "Prepared inputs differ from the random opening's verified search inputs")
        report = study.evaluate_selections(panel, dict(selections=rows, references=references, evaluator_version=table.VERSION))
        require(report["data_kind"] == "locked historical evaluation", "Expected historical evaluation")
        report.update(analysis_role="separate descriptive random-opening follow-up", excluded_from_production=True,
                      source_designations=snapshot["runs"], search_snapshot_sha256=SNAPSHOT_SHA256,
                      first_release_receipt=first_receipt, adapter_sha256=C.sha256_file(__file__))
        cli.write_report(dest, report)
    return dest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evaluate", action="store_true", required=True,
                   help="Read the later-period data for the previously fixed random-opening selections.")
    p.parse_args()
    try:
        print(release(C.ROOT))
    except (OSError, ValueError, RuntimeError) as exc:
        p.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
