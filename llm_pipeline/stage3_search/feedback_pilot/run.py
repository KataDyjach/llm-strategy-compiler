"""One shared Claude opening and four continuations, for the Stage 3 internal experiment and offline checks."""
import argparse
import fcntl
import hashlib
import json
import os
import random
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

from llm_pipeline.stage3_search.evaluator import search
from llm_pipeline.stage3_search.v46 import runner as protocol

from .calls import PilotCalls
from .rich import financial_report, rich_request
from .table import open_table

CAP, START = protocol.CAP, protocol.START
BLOCK = "costpilot_01"
SEED = 271126
LOCAL_ARMS = ("random_llm_start", "tpe_llm_start")
CLAUDE_ARMS = ("scalar", "financial")


def save_json(path, value):
    data = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def require_same(path, value):
    if path.exists():
        if json.loads(path.read_text()) != json.loads(json.dumps(value)):
            raise RuntimeError(f"Existing record differs: {path}")
    else:
        save_json(path, value)


def study_role(internal_pilot):
    return {"purpose": "internal pilot" if internal_pilot else "offline development",
            "repetition": 1 if internal_pilot else None,
            "excluded_from_production": not internal_pilot}


def prepare_manifest(directory, strategy, evaluator, internal_pilot=False):
    local = Path(__file__).parent
    sources = [local / name for name in ("run.py", "rich.py", "table.py", "calls.py")]
    sources.extend([Path(search.__file__), Path(protocol.__file__)])
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    manifest = dict(strategy=strategy, block=BLOCK, seed=SEED, cap=CAP, opening_successes=START,
                    evaluator=evaluator.version, model=protocol.MODEL, max_tokens=protocol.MAX_TOKENS,
                    thinking=protocol.THINKING, prices=protocol.PRICES[protocol.MODEL],
                    sources=hashes, prompt_sources=protocol.src_fingerprints(),
                    optuna=version("optuna"), anthropic=version("anthropic"), **study_role(internal_pilot))
    require_same(directory / "manifest.json", manifest)


def run_pilot(directory, strategy, evaluator, adapter, ceiling_usd, *, internal_pilot=False):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "pilot.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if version("optuna") != search.OPTUNA_VERSION:
            raise RuntimeError(f"Use the project's Optuna {search.OPTUNA_VERSION} environment")
        prepare_manifest(directory, strategy, evaluator, internal_pilot)
        stop_path = directory.parent / "STOP_rep01" if internal_pilot else None
        calls = PilotCalls(directory, adapter, ceiling_usd, stop_path=stop_path)
        return run_locked(directory, strategy, evaluator, calls, internal_pilot)


def run_locked(directory, strategy, evaluator, calls, internal_pilot):
    seed = search.seed_of(SEED, strategy, BLOCK, "settings_order")

    def entry(proposal, trial, phase):
        config, score, error = search.grade(strategy, proposal, evaluator)
        return dict(slot=trial, phase=phase, proposal=proposal, config=config,
                    score_millionths=score, error=error)

    def observations(rows, owner):
        return [protocol.Observation(strategy, BLOCK, owner, row["slot"], row["proposal"],
                                     row["score_millionths"], row["error"]) for row in rows]

    requested = {}

    def record(config):
        key = tuple(sorted(config.items()))
        if key not in requested:
            requested[key] = evaluator.private_record(strategy, config)
        return requested[key]

    def disclosed_rows(rows):
        reports = []
        for row in rows:
            copy = dict(row)
            if row["error"] is None:
                rec = record(row["config"])
                if rec["score_millionths"] != row["score_millionths"]:
                    raise RuntimeError("Stored trial score differs from the financial record")
                copy["financial_report"] = dict(net_sharpe=protocol.pc.score_text(row["score_millionths"]),
                                                **financial_report(rec))
            reports.append(copy)
        return reports

    opening = []
    while len(opening) < CAP and search.finite(opening) < START:
        used = len(opening)
        need = min(START - search.finite(opening), CAP - used)
        body = protocol.build_request(strategy, BLOCK, "opening", observations(opening, "opening"), [], seed)
        text, _ = calls.call("opening", body, used + 1)
        parsed = protocol.parse_reply(text, "array")
        items = parsed.value if parsed.status == "ok" else []
        for idx in range(need):
            proposal = items[idx] if idx < len(items) else None
            opening.append(entry(proposal, used + idx + 1, "opening"))
    digest = search.opening_digest(opening)
    require_same(directory / "opening.json", {"digest": digest, "rows": opening})
    opening_history = observations(opening, "opening")
    opening_id = search.opening_identity("llm", strategy, BLOCK, seed, evaluator.version)
    summaries = {}
    # Each local trajectory replays quickly from its own seed. Publish only a complete,
    # validated search record, so an interrupted or stale partial file never selects an incumbent.
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        for arm in LOCAL_ARMS:
            rows = search.run_arm(arm, strategy, BLOCK, opening, evaluator,
                                  search.seed_of(SEED, strategy, BLOCK, arm),
                                  Path(tmp) / f"{arm}.jsonl", opening_id=opening_id)
            require_same(directory / f"{arm}.json", {"opening_digest": digest, "rows": disclosed_rows(rows)})
            summaries[arm] = search.summary(rows)

    continuations = {arm: [] for arm in CLAUDE_ARMS}
    if search.finite(opening) == START:
        order = list(CLAUDE_ARMS)
        random.Random(search.seed_of(SEED, strategy, BLOCK, "dispatch")).shuffle(order)
        for trial in range(len(opening) + 1, CAP + 1):
            for arm in order:
                own = continuations[arm]
                # Both histories use the frozen scored request contract. Only the financial
                # arm receives diagnostics; no other trajectory is in scope for this request.
                body = protocol.build_request(strategy, BLOCK, "shown", opening_history, observations(own, "shown"), seed)
                if arm == "financial":
                    body = rich_request(body, record)
                text, _ = calls.call(arm, body, trial)
                parsed = protocol.parse_reply(text, "object")
                own.append(entry(parsed.value if parsed.status == "ok" else None, trial, "continuation"))
            print(f"{strategy} completed trial {trial} in both Claude continuations", flush=True)

    for arm, extra in continuations.items():
        rows = opening + extra
        require_same(directory / f"{arm}.json", {"opening_digest": digest, "rows": rows})
        summaries[arm] = search.summary(rows)
    result = {"opening_digest": digest, "opening_trials": len(opening), "opening_finite": search.finite(opening),
              "arms": summaries, "api_usage": calls.summary(), **study_role(internal_pilot)}
    require_same(directory / "result.json", result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--portfolio", choices=["spread", "tangency", "both"], required=True)
    p.add_argument("--paid", action="store_true", help="Explicitly send paid requests instead of the offline check.")
    p.add_argument("--max-usd", type=float, help="Additional pilot ceiling, split equally if both portfolios run.")
    args = p.parse_args()
    if not args.paid:
        from .offline import check
        check(args.portfolio)
        return
    import math
    if args.max_usd is None or not math.isfinite(args.max_usd) or args.max_usd <= 0:
        p.error("--max-usd must be finite and positive")
    if not os.environ.get("ANTHROPIC_API_KEY"):
        p.exit(2, "No ANTHROPIC_API_KEY in this terminal's environment. No call has been made.\n")
    if args.portfolio != "both" or args.max_usd > 10:
        p.error("Repetition 1 is authorized for both portfolios together, up to USD 10 total.")
    root = Path(__file__).resolve().parents[3]
    base = root / "results/stage3/financial_feedback_cost_pilot_20261127"
    base.mkdir(parents=True, exist_ok=True)
    with (base / "rep01.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            p.exit(1, "Repetition 1 is already running. No second run started.\n")
        if (base / "STOP_rep01").exists():
            p.exit(1, "Graceful stop marker STOP_rep01 is set. No further call sent.\n")
        print("Verifying the audited search-period table for repetition 1.", flush=True)
        evaluator = open_table(root)
        adapter = protocol.AnthropicAdapter()
        portfolios = ("spread", "tangency")
        for strategy in portfolios:
            directory = base / strategy
            directory.mkdir(exist_ok=True)
            prepare_manifest(directory, strategy, evaluator, internal_pilot=True)
        total = 0.0
        for strategy in portfolios:
            if (base / "STOP_rep01").exists():
                p.exit(1, "Graceful stop for repetition 1. No further call sent.\n")
            print(f"Starting or resuming {strategy}, repetition 1.", flush=True)
            result = run_pilot(base / strategy, strategy, evaluator, adapter, args.max_usd / len(portfolios),
                               internal_pilot=True)
            total += result["api_usage"]["usd"]
            print(json.dumps({"portfolio": strategy, "api_usage": result["api_usage"]}), flush=True)
        print(f"Repetition 1 complete for spread and tangency. Estimated API cost from receipts: USD {total:.4f}",
              flush=True)


if __name__ == "__main__":
    main()
