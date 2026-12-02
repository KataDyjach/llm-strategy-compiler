"""Later-period evaluation of the trial-64 selections of completed repetitions, one report per repetition.

Covers repetitions collected with the journaled launcher from a random opening or a Claude opening, with every
search method whose 64-trial search record is present (the expanded-feedback continuation is optional). Every archived
trial is first checked against the signed search-period table, and the selections of a repetition are written to
a lock file before any later return is read. Reference configurations are those of the Claude-opening release.

Check only (no later returns are read):
    python -B -m llm_pipeline.stage3_search.later.all_repetitions --opening random --repetitions 1 2 3 4 5 6 --check
Evaluate:
    python -B -m llm_pipeline.stage3_search.later.all_repetitions --opening random --repetitions 1 2 3 4 5 6 --evaluate
"""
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
from llm_pipeline.stage3_search.feedback_pilot import followon, recovery, table
from llm_pipeline.stage3_search.later import selection

RESULTS = Path("results/stage3")
ARCHIVE = RESULTS / "feedback_live_journaled_20261128"
EXTENSION = RESULTS / "random_financial_live_20261130"      # repetition 2: expanded-feedback continuation from the random opening
REFERENCE_LOCK = RESULTS / "claude_opening_runs_1_6_heldout/all_six_selection_lock.json"
REFERENCE_PIN = RESULTS / "claude_opening_runs_1_6_heldout/all_six_selection_receipt.json"
OUTPUT = RESULTS / "later_period_by_repetition"
ARMS = {"random": ("random", "tpe_random_start", "scalar", "financial"),
        "llm": ("random_llm_start", "tpe_llm_start", "scalar", "financial")}
OPTIONAL = ("financial",)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def ledger_path(root, opening, rep, strategy, arm):
    block = Path(f"rep_{rep:03d}") / opening / strategy / f"{arm}.json"
    for base in (ARCHIVE, EXTENSION):
        if (root / base / block).is_file():
            return root / base / block
    return None


def selections(root, opening, reps, evaluator):
    """Check every archived trial against the search-period table and return the trial-64 selection of each method."""
    require(evaluator.read_only is True and evaluator.version == table.VERSION, "Expected the signed read-only search table")
    domain = catalogue.domain()

    @lru_cache(None)
    def score(strategy, key):
        return evaluator(strategy, json.loads(key))

    out, trials = [], 0
    for rep in reps:
        folder = root / ARCHIVE / f"rep_{rep:03d}" / opening
        freeze = recovery.read(folder / f"repetition_{rep:02d}_freeze.json")
        require(freeze["repetition"] == rep and freeze["opening_source"] == opening and freeze["later_period"] == "sealed"
                and freeze["table_version"] == evaluator.version, f"Wrong archive for repetition {rep}, {opening} opening")
        block = freeze["block_id"]
        for strategy in selection.STRATEGIES:
            opened = recovery.read(folder / strategy / "opening.json")
            prefix = opened["rows"]
            require(search.opening_digest(prefix) == opened["digest"] and search.finite(prefix) == search.START,
                    f"Opening of repetition {rep}, {strategy} is incomplete or altered")
            for arm in ARMS[opening]:
                path = ledger_path(root, opening, rep, strategy, arm)
                if path is None:
                    require(arm in OPTIONAL and arm not in freeze["arms"], f"Missing ledger: repetition {rep}, {strategy}, {arm}")
                    continue
                doc = recovery.read(path)
                rows = doc["rows"]
                require(len(rows) == search.CAP and doc["opening_digest"] == opened["digest"]
                        and search.opening_digest(rows[:len(prefix)]) == opened["digest"],
                        f"Different opening or incomplete ledger: repetition {rep}, {strategy}, {arm}")
                for i, row in enumerate(rows, 1):
                    cfg, error = domain.read_proposal(strategy, row["proposal"])
                    observed = (None, error) if cfg is None else tuple(score(strategy, json.dumps(cfg, sort_keys=True)))
                    require(row["slot"] == i and row["config"] == cfg and observed == (row["score_millionths"], row["error"]),
                            f"Archived trial differs from the search table: {rep}/{opening}/{strategy}/{arm}/{i}")
                    trials += 1
                winner = search.summary(rows)["incumbents"][64]
                out.append({"strategy": strategy, "replicate": rep, "block": block, "arm": arm, "checkpoint": 64,
                            "winner_trial": winner["slot"] if winner else None,
                            "config": winner["config"] if winner else None,
                            "score_millionths": winner["score_millionths"] if winner else None})
    return out, trials


def references(root, evaluator):
    require(C.sha256_file(root / REFERENCE_LOCK) == recovery.read(root / REFERENCE_PIN)["sha256"],
            "The reference configurations of the Claude-opening release have changed")
    rows = recovery.read(root / REFERENCE_LOCK)["references"]
    for row in rows:
        require(tuple(evaluator(row["strategy"], row["config"])) == (row["score_millionths"], row["error"]),
                "A reference configuration differs from its search score")
    return rows


def release(root, opening, reps, evaluate):
    from llm_pipeline.stage3_search.feedback_pilot import claude_six_heldout as six
    from llm_pipeline.stage3_search.later import __main__ as cli
    from llm_pipeline.stage3_search.later import engine, study

    dest = root / OUTPUT / opening
    with followon.repetition_lock(dest):
        cli.check_threads()
        evaluator = table.open_table(root)
        chosen, trials = selections(root, opening, reps, evaluator)
        refs = references(root, evaluator)
        inputs = {k: evaluator.panel.fingerprint[k] for k in ("ranked_sha256", "unranked_sha256")}
        del evaluator
        print(f"Verified {trials} search trials; {len(chosen)} trial-64 selections in {len(reps)} repetitions "
              f"({opening} opening). No later returns loaded.", flush=True)
        if not evaluate:
            return None
        locks = {}
        for rep in reps:
            path = dest / f"rep_{rep:03d}_selection_lock.json"
            recovery.record(path, {"schema": "later-period-selections/v1", "opening_source": opening, "repetition": rep,
                                   "periods": selection.PERIODS, "selection_evaluator_version": table.VERSION,
                                   "trial_64_selections": [r for r in chosen if r["replicate"] == rep],
                                   "references": refs, "prepared_search_inputs": inputs})
            locks[rep] = C.sha256_file(path)
        panel, endpoints = None, []
        for rep in reps:
            expected = [r for r in chosen if r["replicate"] == rep]
            path = dest / f"rep_{rep:03d}_later_report.json"
            if not path.exists():
                if panel is None:
                    panel = engine.load_later_panel(root)
                    require(all(panel.fingerprint.get(k) == v for k, v in inputs.items()),
                            "The later evaluation uses different prepared financial files")
                print(f"Evaluating repetition {rep} ({opening} opening).", flush=True)
                report = study.evaluate_selections(panel, {"selections": expected, "references": refs,
                                                            "evaluator_version": table.VERSION})
                report.update(opening_source=opening, repetition=rep, selection_lock_sha256=locks[rep],
                              operator_sha256=C.sha256_file(__file__))
                six.verified_rows(report, expected, refs)
                cli.write_report(path, report)
            report = recovery.read(path)
            require(report["selection_lock_sha256"] == locks[rep], f"The report of repetition {rep} belongs to other selections")
            endpoints.extend(six.verified_rows(report, expected, refs))
        endpoints.sort(key=lambda r: (r["replicate"], selection.STRATEGIES.index(r["strategy"]), ARMS[opening].index(r["arm"])))
        index = dest / f"trial_64_results_reps_{'-'.join(map(str, reps))}.json"
        recovery.record(index, {"opening_source": opening, "repetitions": list(reps), "selection_lock_sha256": locks,
                                "trial_64_results": endpoints})
        print("\nRun  Portfolio  Method                Search Sharpe  Later Sharpe")
        for r in endpoints:
            a, b = r["score_millionths"], r["later_net_sharpe"]
            print(f"{r['replicate']:>3}  {r['strategy']:<8}   {r['arm']:<18}  "
                  f"{(f'{a / 1e6:.6f}' if a is not None else 'undefined'):>12}  "
                  f"{(f'{b:.6f}' if b is not None else str(r['later_error'] or 'undefined')):>12}")
        print(f"\nWrote {index}")
        return index


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--opening", choices=tuple(ARMS), required=True)
    p.add_argument("--repetitions", type=int, nargs="+", required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Verify the search archives without reading later returns.")
    mode.add_argument("--evaluate", action="store_true", help="Lock the selections and compute the later-period results.")
    args = p.parse_args(argv)
    reps = sorted(set(args.repetitions))
    try:
        release(C.ROOT, args.opening, reps, args.evaluate)
    except (OSError, ValueError, RuntimeError) as exc:
        p.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
