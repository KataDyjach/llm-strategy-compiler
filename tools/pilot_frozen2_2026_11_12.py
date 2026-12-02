"""Code generation runs of the reported design: every generated task (25 characteristics and the levels L2, L3 and L4) under both
task texts (frozen2_a: level A; frozen2_b: level B), one attempt number at a time, with the model's reasoning summaries stored and
error-only repair: a reply that delivers no valid result is given its own error message and may answer again, up to three times;
a program that runs is told nothing. The first reply of each conversation is recorded apart from the result after repair.

  python3 tools/pilot_frozen2_2026_11_12.py --check              reads and hashes everything, contacts nothing
  python3 tools/pilot_frozen2_2026_11_12.py --only 12 26 L2      those tasks only
  python3 tools/pilot_frozen2_2026_11_12.py --runs 10            attempts 1 to 10 of every task (the ten reported rounds)

A second start continues where the first stopped. Results: results/stage2/frozen2_pilot_20261112/outcomes.json.
Before any request the script requires the offline check record data/_build/frozen2_design_20261112/preflight.json, written by
tools/audit_frozen_design_2026_11_11.py; neither is part of this repository."""
import argparse, fcntl, hashlib, json, os, random, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from llm_pipeline.stage2_codegen import ab_spec, contract, grader_l1
from llm_pipeline.stage2_codegen.contract import generated_rows
from llm_pipeline.stage2_codegen.levels import CONTRACT

MODEL = "claude-sonnet-5-5"
OUT = ROOT / "results/stage2/frozen2_pilot_20261112"
FIRST_RUN = 1
PREFLIGHT = ROOT / "data/_build/frozen2_design_20261112/preflight.json"
LEVELS = ["L2", "L3", "L4"]
TASKS = [*generated_rows("oracle_1"), *LEVELS]
ARMS = ["frozen2_a", "frozen2_b"]
EXTRA_BUDGET_USD = 30.0      # budget above the spending on record when a batch begins


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(2 ** 20), b""): h.update(chunk)
    return h.hexdigest()


def build_signature():
    code = ROOT / "llm_pipeline/stage2_codegen"
    files = {Path(ab_spec.__file__), *(ab_spec.view_path(a) for a in ARMS)}
    files.update(code / f for f in ["run_l1.py", "run_levels.py", "contract.py", "levels.py", "grader_l1.py", "grader_levels.py"])
    l1 = ROOT / "data/stage2_l1"; lv = ROOT / "data/stage2_levels/oracle_1"
    files.update([l1 / "schema.json", lv / "schema.json"])
    for row in generated_rows("oracle_1"):
        files.add(l1 / "targets" / contract.target_name(row))
        files.update(l1 / "inputs" / name for name in contract.L1[row][3])
    for level in LEVELS:
        files.update(lv / level / "inputs" / name for name in CONTRACT[level]["inputs"]["oracle_1"])
        files.update(p for p in (lv / level / "targets").glob("*") if p.is_file() and p.name != ".DS_Store")
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(files)}


def verify():
    import pandas as pd
    months = pd.period_range("2003-08", "2020-09", freq="M")
    if (grader_l1.WINDOW_FIRST, grader_l1.WINDOW_LAST) != ((months[0] - 1).to_timestamp("M"), (months[-1] - 1).to_timestamp("M")):
        raise SystemExit("L1 grading dates differ from the formation months of the study sample.")
    if len(TASKS) != 28 or ARMS != ["frozen2_a", "frozen2_b"]:
        raise SystemExit("Expected 28 tasks and the conditions frozen2_a and frozen2_b.")
    if not PREFLIGHT.exists():
        raise SystemExit("Run the offline check first: python3 tools/audit_frozen_design_2026_11_11.py --save")
    pre = json.loads(PREFLIGHT.read_text())
    for arm in ARMS:
        ab_spec.validate_generation(argparse.Namespace(source=arm, oracle="oracle_1", max_repairs=0))
        if pre["condition_sha256"].get(arm) != ab_spec.fingerprint(arm):
            raise SystemExit(f"{arm}: the served file changed since the offline check. Run the check again.")
    if pre.get("stdio_task_payloads_verified") != 56 or pre.get("paid_calls") != 0:
        raise SystemExit("The offline check on record is not the full one.")


def cell(task, arm, run=1):
    if task in LEVELS:
        return ROOT / "results/stage2" / task.lower() / MODEL / "oracle_1" / arm / f"run{run}/attempt0"
    return ROOT / "results/stage2/l1" / MODEL / "oracle_1" / arm / f"row{task:02d}" / f"run{run}/attempt0"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="read and hash the build without contacting the model")
    ap.add_argument("--only", nargs="+", help="run only these tasks, for example: 12 26 L2")
    ap.add_argument("--runs", type=int, default=3, help="the last attempt number to make (default 3: attempts 1 to 3)")
    args = ap.parse_args()
    os.chdir(ROOT)
    verify()
    hashes = build_signature()
    print(f"Verified {len(hashes)} code, specification, input and reference files; the offline check on record matches.", flush=True)
    if args.check:
        return
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit("Run from the Terminal that has ANTHROPIC_API_KEY set.")
    subprocess.run(["docker", "image", "inspect", grader_l1.IMAGE], stdout=subprocess.DEVNULL, check=True)
    OUT.mkdir(parents=True, exist_ok=True)
    only = None if not args.only else {t if t in LEVELS else int(t) for t in args.only}
    with (OUT / "batch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_batch(hashes, only, args.runs)


def run_batch(hashes, only, runs):
    orders = {}
    for run in range(FIRST_RUN, runs + 1):
        rng = random.Random(20261112 * 10 + run)
        orders[str(run)] = []
        for task in TASKS:
            arms = list(ARMS); rng.shuffle(arms)
            orders[str(run)].extend([task, arm] for arm in arms)
    plan = OUT / "plan.json"
    settings = {"model": MODEL, "repairs": "error only, at most 3", "files": hashes}
    if plan.exists():
        stored = json.loads(plan.read_text())
        if stored["settings"] != json.loads(json.dumps(settings)):
            raise SystemExit("Files or settings changed since this pilot began. Keep the existing results and start a new pilot version.")
        for run, order in stored["orders"].items():
            if run in orders and orders[run] != order:
                raise SystemExit("The stored order of the pilot differs from this program's.")
        stored["orders"].update(orders); orders = stored["orders"]; limit = stored["cumulative_budget_usd"]
    else:
        for task, arm in orders[str(FIRST_RUN)]:
            if cell(task, arm, FIRST_RUN).parent.exists():
                raise SystemExit(f"Outputs already exist for {task}, {arm} outside this pilot. Review them before launching.")
        spend = ROOT / "results/stage2/spend.json"
        previous = json.loads(spend.read_text())["usd"] if spend.exists() else 0
        limit = previous + EXTRA_BUDGET_USD
    plan.write_text(json.dumps({"settings": settings, "orders": orders, "cumulative_budget_usd": limit}, indent=2))
    done = OUT / "outcomes.json"
    rows = json.loads(done.read_text()) if done.exists() else []
    have = {(r["task"], r["condition"], r["run"]) for r in rows}
    for run in range(FIRST_RUN, runs + 1):
        for task, arm in orders[str(run)]:
            if (only is not None and task not in only) or (task, arm, run) in have:
                continue
            level = task in LEVELS
            module = "llm_pipeline.stage2_codegen.run_levels" if level else "llm_pipeline.stage2_codegen.run_l1"
            extra = ["generate", "--level", task] if level else ["--rows", str(task), "--no-cross-grade"]
            cmd = [sys.executable, "-m", module, *extra, "--oracle", "oracle_1", "--model", MODEL, "--source", arm,
                   "--first-run", str(run), "--runs", str(run), "--max-repairs", str(ab_spec.REPAIR_MAX), "--budget-usd", str(limit)]     # only this attempt; earlier ones are not touched
            print(f"=== attempt {run}: {task} {arm}", flush=True)
            subprocess.run(cmd, check=True)
            attempt = cell(task, arm, run)
            if not (attempt / "grade.json").exists() or not (attempt / "record.json").exists():
                raise SystemExit(f"No complete first-attempt record for {task}, {arm}, attempt {run}. Check the runner output and the spending guard.")
            rec = json.loads((attempt / "record.json").read_text()); grade = json.loads((attempt / "grade.json").read_text())
            later = sorted((d for d in attempt.parent.glob("attempt*") if (d / "grade.json").exists() and (d / "record.json").exists()), key=lambda d: int(d.name[7:]))
            last_rec = json.loads((later[-1] / "record.json").read_text()); last_grade = json.loads((later[-1] / "grade.json").read_text())
            if later[0] != attempt or any(json.loads((d / "record.json").read_text()).get("repair_sent") is not True for d in later[:-1]):
                raise SystemExit(f"The stored replies of {task}, {arm}, attempt {run} are not a first reply followed by error repairs.")
            if any(json.loads((d / "grade.json").read_text()).get("check") == "grading" for d in later):
                raise SystemExit(f"The grader itself failed on {task}, {arm}, attempt {run} (not the model's fault; nothing is recorded). "
                                 f"Read the 'message' in the grade.json of that attempt first: if Docker failed, move the folder {attempt.parent.relative_to(ROOT)} aside and start again; "
                                 "if the program's own output made the comparison fail, ask before moving anything.")
            if last_grade.get("outcome") != "equivalent" and last_rec.get("repair_sent"):
                raise SystemExit(f"The conversation of {task}, {arm}, attempt {run} ended before its repair was answered "
                                 "(spending limit or interruption; nothing is recorded). After an interruption, start again to continue it. "
                                 f"After the spending limit, raise cumulative_budget_usd in {plan.relative_to(ROOT)} first.")
            if grade.get("outcome") == "benchmark_fault" or rec["settings"]["served_visible_sha256"] != ab_spec.fingerprint(arm):
                raise SystemExit(f"Grader fault or payload mismatch for {task}, {arm}, attempt {run}.")
            calls = [c.get("tool") for c in rec.get("tool_calls", []) if isinstance(c, dict)]
            summaries_all = [b.get("thinking", "") for m in last_rec.get("messages_after", []) if isinstance(m.get("content"), list)
                             for b in m["content"] if isinstance(b, dict) and b.get("type") == "thinking"]
            summaries = [b.get("thinking", "") for m in rec.get("messages_after", []) if isinstance(m.get("content"), list)
                         for b in m["content"] if isinstance(b, dict) and b.get("type") == "thinking"]
            rows.append({"task": task, "condition": arm, "run": run, "outcome": grade.get("outcome"),
                         "outcome_after_repair": last_grade.get("outcome"), "error_repairs_used": len(later) - 1,
                         "usd": round(sum(json.loads((d / "record.json").read_text()).get("usd") or 0 for d in later), 6),
                         "get_task_called": "get_task" in calls, "tool_calls": calls,
                         "reasoning_blocks": len(summaries), "reasoning_summary_characters": sum(len(x) for x in summaries),      # the first reply
                         "reasoning_blocks_all_attempts": len(summaries_all), "reasoning_summary_characters_all_attempts": sum(len(x) for x in summaries_all),
                         "share_within_tolerance": grade.get("share_within_tolerance"), "rank_correlation_within_month_median": grade.get("spearman_within_month_median"),
                         "attempt_dir": str(attempt.relative_to(ROOT))})
            done.write_text(json.dumps(rows, indent=2))
    if build_signature() != hashes:
        raise SystemExit("A pilot file changed while running. Review this batch before using its grades.")
    n = {a: sum(1 for r in rows if r["condition"] == a and r["outcome"] == "equivalent") for a in ARMS}
    after = {a: sum(1 for r in rows if r["condition"] == a and r.get("outcome_after_repair") == "equivalent") for a in ARMS}
    print(f"Reproduced the reference after error repairs: {after}")
    total = sum(len(o) for r, o in orders.items() if FIRST_RUN <= int(r) <= runs)
    print(f"Finished {len(rows)} of {total} first attempts. Reproduced the reference: {n}. Results: {done.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
