"""Run one versioned Stage 3 repetition from either a shared Claude or a shared random opening."""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
from importlib.metadata import version
import json
import math
import re
from pathlib import Path
import random

from llm_pipeline.stage3_search.evaluator import search
from llm_pipeline.stage3_search.v46 import runner as protocol

from . import calls as call_module, new_prompt, rich, run as original, table

STRATEGIES = ("spread", "tangency")
ARMS = {
    "llm": (("random_llm_start", "tpe_llm_start"), ("scalar", "financial")),
    "random": (("random", "tpe_random_start"), ("scalar",)),
}
MASTER_SEED = 281126
ARCHIVE = Path("results/stage3/feedback_followon_20261128")
ROLE = "offline follow-on rehearsal"


@contextmanager
def repetition_lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another writer owns {directory}") from exc
        yield


def file_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def freeze_repetition(folder, repetition, opening, evaluator, ceiling_usd, role):
    """Write both manifests and the common freeze before the first dispatch. Check identical bytes on resume."""
    block = f"rep_{repetition:03d}_{opening}"
    offline = role == ROLE
    local_files = (Path(__file__).with_name("followon_live.py"), Path(__file__), Path(original.__file__), Path(new_prompt.__file__), Path(call_module.__file__),
                   Path(table.__file__), Path(rich.__file__), Path(search.__file__), protocol.HERE / "receipt.py")
    fingerprints = {p.name: file_digest(p) for p in local_files}
    local_arms, model_arms = ARMS[opening]
    common = dict(block=block, repetition=repetition, opening_source=opening, arms=[*local_arms, *model_arms],
                  seed=MASTER_SEED, evaluator=evaluator.version, cap=search.CAP, opening_successes=search.START,
                  prompt_version=new_prompt.VERSION, purpose=role, excluded_from_production=(role != "confirmatory"), offline=offline,
                  adapter="local scripted replies" if offline else "Claude Messages API",
                  model=protocol.MODEL, max_tokens=protocol.MAX_TOKENS, thinking=protocol.THINKING,
                  prices=protocol.PRICES[protocol.MODEL], sources=fingerprints, prompt_sources=protocol.src_fingerprints(),
                  optuna=version("optuna"), anthropic=version("anthropic"))
    hashes = {}
    for strategy in STRATEGIES:
        directory = folder / strategy
        directory.mkdir(exist_ok=True)
        # Use identical menu ordering across the two opening sources within this repetition/portfolio.
        seeds = {"settings_order": search.seed_of(MASTER_SEED, strategy, f"rep_{repetition:03d}", "settings_order")}
        for stream in ("random_opening", "dispatch", *local_arms):
            seeds[stream] = search.seed_of(MASTER_SEED, strategy, block, stream)
        path = directory / "manifest.json"
        original.require_same(path, dict(common, strategy=strategy, seeds=seeds,
                                         accounting_ceiling_per_portfolio=ceiling_usd / len(STRATEGIES)))
        hashes[strategy] = file_digest(path)
    freeze = dict(block_id=block, repetition=repetition, opening_source=opening, protocol_role=role,
                  excluded_from_production=common["excluded_from_production"], strategies=list(STRATEGIES), master_seed=MASTER_SEED,
                  table_version=evaluator.version, trial_budget_per_arm=search.CAP, finite_opening_trials=search.START,
                  arms=common["arms"], accounting_ceiling_usd=ceiling_usd, later_period="sealed",
                  endpoint="highest finite six-decimal search-period net Sharpe at trial 64; earliest trial wins ties",
                  checkpoints=list(search.CHECKPOINTS), opening_shared_within_portfolio=True, offline=offline,
                  portfolio_manifest_sha256=hashes)
    original.require_same(folder / f"repetition_{repetition:02d}_freeze.json", freeze)
    return freeze


def observation_list(strategy, block, rows, owner):
    return [protocol.Observation(strategy, block, owner, row["slot"], row["proposal"],
                                 row["score_millionths"], row["error"]) for row in rows]


def score_row(strategy, trial, proposal, phase, evaluator):
    config, score, error = search.grade(strategy, proposal, evaluator)
    return dict(slot=trial, phase=phase, proposal=proposal, config=config, score_millionths=score, error=error)


def run_portfolio(folder, strategy, evaluator, adapter, freeze):
    directory = folder / strategy
    path = directory / "manifest.json"
    if file_digest(path) != freeze["portfolio_manifest_sha256"][strategy]:
        raise RuntimeError(f"Altered portfolio manifest: {path}")
    meta = json.loads(path.read_text())
    source, block, seeds = meta["opening_source"], meta["block"], meta["seeds"]
    if meta["offline"] and getattr(adapter, "offline_only", False) is not True:
        raise ValueError("The rehearsal accepts only explicitly offline model adapters")
    calls = call_module.PilotCalls(directory, adapter, meta["accounting_ceiling_per_portfolio"], stop_path=folder / "STOP")
    # A completed archive may be audited and replayed, but must never buy missing historical replies.
    def call_or_replay(arm, body, trial):
        if (directory / "result.json").exists() and not (directory / f"replies/{arm}_{trial:03d}.json").exists():
            raise RuntimeError(f"Completed archive missing response for {arm}, trial {trial}")
        return calls.call(arm, body, trial)[0]

    if source == "random":
        rows = search.random_opening(strategy, evaluator, seeds["random_opening"], path=directory / "random_opening.jsonl",
                                     block=block)
        opening_rows = [dict(row, phase="opening") for row in rows]
    else:
        opening_rows = []
        while len(opening_rows) < search.CAP and search.finite(opening_rows) < search.START:
            used = len(opening_rows)
            need = min(search.START - search.finite(opening_rows), search.CAP - used)
            observations = observation_list(strategy, block, opening_rows, "opening")
            body = new_prompt.build_request(strategy, block, "opening", observations, [], seeds["settings_order"])
            reply = protocol.parse_reply(call_or_replay("opening", body, used + 1), "array")
            items = reply.value if reply.status == "ok" else []
            for idx in range(need):
                proposal = items[idx] if idx < len(items) else None
                opening_rows.append(score_row(strategy, used + idx + 1, proposal, "opening", evaluator))

    digest = search.opening_digest(opening_rows)
    opening_seed = seeds["settings_order"] if source == "llm" else seeds["random_opening"]
    identity = search.opening_identity(source, strategy, block, opening_seed, evaluator.version)
    original.require_same(directory / "opening.json", {"digest": digest, "opening_id": identity, "rows": opening_rows})
    observed_opening = observation_list(strategy, block, opening_rows, "opening")
    local_arms, model_arms = ARMS[source]
    summaries = {}

    def save_arm(arm, rows):
        original.require_same(directory / f"{arm}.json", {"opening_digest": digest, "opening_id": identity,
                                                          "rows": rows})
        summaries[arm] = search.summary(rows)

    for arm in local_arms:
        rows = search.run_arm(arm, strategy, block, opening_rows, evaluator, seeds[arm],
                              directory / f"{arm}.jsonl", opening_id=identity)
        save_arm(arm, rows)

    histories = {arm: [] for arm in model_arms}
    order = list(model_arms)
    random.Random(seeds["dispatch"]).shuffle(order)
    requested = {}

    def lookup_record(config):
        key = tuple(sorted(config.items()))
        if key not in requested:
            requested[key] = evaluator.private_record(strategy, config)
        return requested[key]

    if search.finite(opening_rows) == search.START:
        for trial in range(len(opening_rows) + 1, search.CAP + 1):
            for arm in order:
                history = observation_list(strategy, block, histories[arm], "shown")
                body = new_prompt.build_request(strategy, block, arm, observed_opening, history, seeds["settings_order"],
                                                lookup_record=lookup_record if arm == "financial" else None)
                reply = protocol.parse_reply(call_or_replay(arm, body, trial), "object")
                proposal = reply.value if reply.status == "ok" else None
                histories[arm].append(score_row(strategy, trial, proposal, "continuation", evaluator))
            print(f"{strategy} {source} opening: completed trial {trial}", flush=True)
    for arm in model_arms:
        save_arm(arm, opening_rows + histories[arm])
    result = dict(repetition=meta["repetition"], purpose=meta["purpose"],
                  excluded_from_production=meta["excluded_from_production"],
                  opening_digest=digest, opening_trials=len(opening_rows), opening_finite=search.finite(opening_rows),
                  arms=summaries)
    usage = calls.summary()
    if meta["offline"]:
        result.update(simulated_usage=usage, external_model_calls=0, actual_api_cost_usd=0)
    else:
        result.update(api_usage=usage, external_model_calls=usage["calls"])
    original.require_same(directory / "result.json", result)
    return result


def run_repetition(base, repetition, opening, evaluator, adapter_for, ceiling_usd=1):
    """Run or resume a local, explicitly offline rehearsal with an archive of scripted replies."""
    return _run_repetition(base, repetition, opening, evaluator, adapter_for, ceiling_usd, ROLE)


def _run_repetition(base, repetition, opening, evaluator, adapter_for, ceiling_usd, role):
    if type(repetition) is not int or repetition <= 0 or opening not in ARMS:
        raise ValueError("Expected a positive repetition identifier and a registered opening source")
    if not math.isfinite(ceiling_usd) or ceiling_usd <= 0:
        raise ValueError("Expected a positive finite spending limit")
    if version("optuna") != search.OPTUNA_VERSION:
        raise RuntimeError(f"Use the project's Optuna {search.OPTUNA_VERSION} environment")
    folder = Path(base) / f"rep_{repetition:03d}" / opening
    with repetition_lock(folder):
        freeze = freeze_repetition(folder, repetition, opening, evaluator, ceiling_usd, role)
        results = {}
        for strategy in STRATEGIES:
            if (folder / "STOP").exists():
                raise SystemExit(f"Graceful stop at {folder / 'STOP'}. Confirmed replies are saved.")
            results[strategy] = run_portfolio(folder, strategy, evaluator, adapter_for(strategy), freeze)
        return results


class ScriptedProvider:
    """Generate reproducible provider-format fixture replies using the visible request and a rehearsal seed."""
    offline_only = True

    def __init__(self, strategy, repetition, opening):
        self.strategy = strategy
        self.seed = search.seed_of(MASTER_SEED, strategy, f"rep_{repetition:03d}_{opening}", "scripted")
        self.calls = 0

    def send(self, body):
        request = json.loads(body)
        request_id = hashlib.sha256(self.seed.to_bytes(4, "big") + body).hexdigest()
        rng = random.Random(request_id)
        match = re.search(r"Submit exactly (\d+) configurations? as one JSON array", request["request"])
        if match:
            value = [search.random_proposal(self.strategy, rng) for _ in range(int(match.group(1)))]
        elif "JSON object" in request["request"]:
            value = search.random_proposal(self.strategy, rng)
        else:
            raise ValueError("Unexpected model request shape during offline rehearsal")
        self.calls += 1
        text = json.dumps(value)
        content = [{"type": "text", "text": text}]
        return text, {"id": f"offline-{request_id}", "content": content}, {"input_tokens": 0, "output_tokens": 0}


def main():
    p = argparse.ArgumentParser(description=__doc__ + " CLI uses only scripted replies and a local, read-only table.")
    p.add_argument("--opening", required=True, choices=tuple(ARMS))
    p.add_argument("--repetition", required=True, type=int)
    args = p.parse_args()
    if args.repetition <= 0:
        p.error("Use a positive repetition identifier")
    root = Path(__file__).resolve().parents[3]
    print("Verifying the released search-period table. Offline rehearsal with scripted replies.", flush=True)
    evaluator = table.open_table(root)
    results = run_repetition(root / ARCHIVE, args.repetition, args.opening, evaluator,
                             lambda strategy: ScriptedProvider(strategy, args.repetition, args.opening))
    print(json.dumps({"external_model_calls": 0, "usd": 0, "purpose": ROLE, "repetition": args.repetition,
                      "opening": args.opening, "completed_trials": {
                          s: {a: v["slots"] for a, v in record["arms"].items()} for s, record in results.items()
                      }}), flush=True)


if __name__ == "__main__":
    main()
