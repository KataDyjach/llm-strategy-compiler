"""Four prospective continuations per random opening; match the five missing repetition IDs."""
import argparse
from datetime import datetime, timezone
from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import tempfile

from llm_pipeline.stage3_search.evaluator import search
from llm_pipeline.stage3_search.v46 import runner as protocol
from . import followon, followon_live, new_prompt, random_financial, recoverable_live, recovery, rich, run as original, table

REPS = (4, 5, 6, 1, 3)
PRIMARY = (4, 5, 6)
ARMS = ("random", "tpe_random_start", "scalar", "financial")
LOCAL = tuple(ARMS[:2])
MODEL = tuple(ARMS[2:])
CAP_USD = 8
SERIES = Path("results/stage3/random_opening_five_additional_20261130")
ARCHIVE = recoverable_live.LIVE_ARCHIVE
LEGACY = Path("results/stage3/financial_feedback_cost_pilot_20261127")
LEGACY_VERSION = "costpilot_01-original-renderer"
COMMON = ("anthropic", "cap", "evaluator", "max_tokens", "model", "optuna", "prices", "thinking")


class LegacyPrompt:
    __file__ = __file__
    VERSION = LEGACY_VERSION

    @staticmethod
    def build_request(strategy, block, mode, opening, continuation, order_seed, *, lookup_record=None):
        if mode not in MODEL:
            raise ValueError("A random opening needs only scalar and financial continuation prompts")
        body = protocol.build_request(strategy, block, "shown", opening, continuation, order_seed)
        return rich.rich_request(body, lookup_record) if mode == "financial" else body


def engine_for(rep):
    """Configure a private instance of the archived runner; legacy module and other processes stay untouched."""
    spec = spec_from_file_location(f"{__package__}._random_four_followon", followon.__file__)
    engine = module_from_spec(spec)
    spec.loader.exec_module(engine)
    engine.ARMS = {**followon.ARMS, "random": (LOCAL, MODEL)}
    if rep == 1:
        engine.new_prompt = LegacyPrompt
    return engine


def block(rep, opening="random"):
    return Path(f"rep_{rep:03d}") / opening


def claude_folder(root, rep):
    return root / LEGACY if rep == 1 else root / ARCHIVE / block(rep, "llm")


def legacy_seed(strategy):
    return search.seed_of(original.SEED, strategy, original.BLOCK, "settings_order")


def role(rep):
    return "confirmatory" if rep in PRIMARY else "prospectively collected supplementary"


def verify_legacy_prompts(root, evaluator):
    """Replay the historical inputs with the archived menu order; expose nothing to a provider."""
    count = 0
    for s in followon.STRATEGIES:
        folder = root / LEGACY / s
        opening = recovery.read(folder / "opening.json")["rows"]
        observations = followon.observation_list(s, original.BLOCK, opening, "opening")
        @lru_cache(maxsize=None)
        def lookup(items):
            return evaluator.private_record(s, dict(items))
        for arm in MODEL:
            rows = recovery.read(folder / f"{arm}.json")["rows"]
            if len(rows) != search.CAP or [r["config"] for r in rows[:len(opening)]] != [r["config"] for r in opening]:
                raise ValueError("Legacy continuation has an incomplete or different opening")
            for trial in range(len(opening) + 1, search.CAP + 1):
                history = followon.observation_list(s, original.BLOCK, rows[len(opening):trial-1], "shown")
                body = LegacyPrompt.build_request(s, original.BLOCK, arm, observations, history, legacy_seed(s),
                                                  lookup_record=lambda cfg: lookup(tuple(sorted(cfg.items()))))
                if (folder / f"requests/{arm}_{trial:03d}.json").read_bytes() != body:
                    raise ValueError(f"Original prompt does not reproduce: {s} {arm} trial {trial}")
                count += 1
    if count != 224:
        raise ValueError("Missing archived legacy requests")
    return count


def historical_inputs(root):
    """Bind every published result used for the two-opening summaries, including the separate fourth arm."""
    paths = []
    for rep in range(1, 7):
        folder = claude_folder(root, rep)
        paths.append(folder / f"repetition_{rep:02d}_freeze.json")
        for s in followon.STRATEGIES:
            paths.extend([folder / s / "manifest.json", folder / s / "result.json"])
    for base in (ARCHIVE, random_financial.LIVE_ARCHIVE):
        folder = root / base / block(2)
        paths.append(folder / "repetition_02_freeze.json")
        for s in followon.STRATEGIES:
            paths.append(folder / s / "result.json")
    return {str(p.relative_to(root)): followon.file_digest(p) for p in paths}


def verify_environment(root, evaluator):
    if evaluator.version != table.VERSION or getattr(evaluator, "read_only", False) is not True:
        raise ValueError("This command requires the released read-only search-period evaluator")
    original_validation = verify_legacy_prompts(root, evaluator)
    with tempfile.TemporaryDirectory() as td:
        scratch = Path(td)
        engine_for(4).freeze_repetition(scratch, 4, "random", evaluator, CAP_USD, role(4))
        for s in followon.STRATEGIES:
            baseline = claude_folder(root, 4) / s
            recovery.verify_pin(baseline)
            current = recovery.read(scratch / s / "manifest.json")
            reference = recovery.read(baseline / "manifest.json")
            if any(current[k] != reference[k] for k in (*COMMON, "prompt_sources", "prompt_version", "sources")):
                raise ValueError("The search environment differs from the revised Claude-opening run")
            legacy = recovery.read(root / LEGACY / s / "manifest.json")
            if any(current[k] != legacy[k] for k in COMMON):
                raise ValueError("The provider, evaluator or financial contract differs from the original run")
    return original_validation


def study_plan(root, evaluator, verified):
    return dict(repetitions=list(REPS), existing_random_repetition=2, primary_matched_ids=list(PRIMARY),
                portfolios=list(followon.STRATEGIES), arms=list(ARMS), trial_budget=search.CAP,
                opening_successes=search.START, opening_source="random", usd_per_portfolio=CAP_USD / 2,
                usd_per_repetition=CAP_USD, maximum_usd=CAP_USD * len(REPS), evaluator=evaluator.version,
                model=protocol.MODEL, snapshots=historical_inputs(root), operator_sha256=followon.file_digest(__file__),
                dispatch_sources={p.name: followon.file_digest(p) for p in
                                  (Path(recovery.__file__), Path(recoverable_live.__file__))},
                matched_original_prompt_bytes=verified, others_prompt=new_prompt.VERSION, legacy_prompt=LEGACY_VERSION,
                estimand="For each portfolio and repetition, average the two opening-specific scalar Claude minus TPE "
                        "trial-64 best net-Sharpe differences, with equal opening-type weights.",
                eligibility="Repetitions 4–6 constitute the primary matched cohort. R1 used the original prompt and "
                            "its pilot selection rule; R2 collected the fourth random arm later; R3's Claude side "
                            "was a separate pilot. Retain all six as labelled descriptive results. "
                            "New random branches were planned after viewing historical Claude search results.",
                secondary="Expanded minus scalar Claude by trial 64, separately by portfolio and opening. "
                          "Retain 8/16/32/64 checkpoints, all charged trials, and all four arms.",
                inputs="Only released search-period outcomes are used by this operator.")


def freeze_block(root, rep, evaluator):
    folder = root / ARCHIVE / block(rep)
    engine = engine_for(rep)
    with followon.repetition_lock(folder), tempfile.TemporaryDirectory() as td:
        scratch = Path(td)
        freeze = engine.freeze_repetition(scratch, rep, "random", evaluator, CAP_USD, role(rep))
        if freeze["arms"] != list(ARMS):
            raise ValueError("The prospective freeze must include all four arms")
        for s in followon.STRATEGIES:
            baseline = claude_folder(root, rep) / s
            ref = recovery.read(baseline / "manifest.json")
            meta = recovery.read(scratch / s / "manifest.json")
            if rep == 1:
                meta["seeds"]["settings_order"] = legacy_seed(s)
            elif (meta["seeds"]["settings_order"] != ref["seeds"]["settings_order"] or
                  meta["prompt_version"] != ref["prompt_version"]):
                raise ValueError("Matched repetition menu order or prompt differs from its Claude opening")
            meta["paired_claude_manifest_sha256"] = followon.file_digest(baseline / "manifest.json")
            meta["four_arm_operator_sha256"] = followon.file_digest(__file__)
            target = folder / s / "manifest.json"
            target.parent.mkdir(exist_ok=True)
            original.require_same(target, meta)
            freeze["portfolio_manifest_sha256"][s] = followon.file_digest(target)
        original.require_same(folder / f"repetition_{rep:02d}_freeze.json", freeze)


def ensure_unclaimed(root):
    registered = (root / SERIES / "analysis_plan.json").is_file()
    for rep in REPS:
        earlier = root / followon_live.LIVE_ARCHIVE / block(rep)
        current = root / ARCHIVE / block(rep)
        if earlier.exists() and any(earlier.iterdir()):
            raise ValueError(f"Earlier live launcher already used {earlier}")
        if not registered and current.exists() and any(p.name != "run.lock" for p in current.iterdir()):
            raise ValueError(f"An unregistered random-opening run already exists at {current}")


def record_plan(root, evaluator, verified):
    """Called under the series writer lock. Complete all five block freezes before model dispatch."""
    ensure_unclaimed(root)
    folder = root / SERIES
    original.require_same(folder / "analysis_plan.json", study_plan(root, evaluator, verified))
    filename = folder / "collection_timing.json"
    if not filename.exists():
        # This chronology is a point-in-time record on first freeze, preserved on resume.
        heldout_dir = root / "results/stage3/claude_opening_runs_4_6_heldout"
        original.require_same(filename, {"recorded_utc": datetime.now(timezone.utc).isoformat(),
                                        "existing_claude_heldout_lock": (heldout_dir / "selection_lock.json").exists(),
                                        "existing_published_claude_heldout_report": (heldout_dir / "heldout_report.json").exists()})
    for rep in REPS:
        freeze_block(root, rep, evaluator)


def checkpoint_value(summary):
    if summary["slots"] != search.CAP:
        raise ValueError("Saved arm did not finish its 64-trial search")
    incumbent = summary["incumbents"].get("64")
    return None if incumbent is None else incumbent["score_millionths"]


def collect(root):
    """Summarize every paired ID, preserving the original cohort labels and financial-arm collection order."""
    rows, total, calls = [], 0, 0
    for rep in range(1, 7):
        for s in followon.STRATEGIES:
            directory = root / ARCHIVE / block(rep) / s
            result = recovery.read(directory / "result.json")
            rarms = dict(result["arms"])
            if rep == 2:
                added = recovery.read(root / random_financial.LIVE_ARCHIVE / block(rep) / s / "result.json")
                if added["opening_digest"] != result["opening_digest"]:
                    raise ValueError("Repetition 2 fourth arm belongs to another opening")
                rarms["financial"] = added["arms"]["financial"]
            else:
                recovery.verify_pin(directory)
                if result["purpose"] != role(rep) or result["repetition"] != rep:
                    raise ValueError("New result differs from its prespecified study role")
                total += result["api_usage"]["usd"]
                calls += result["external_model_calls"]
            if set(rarms) != set(ARMS):
                raise ValueError("Incomplete random-opening block")
            carms = recovery.read(claude_folder(root, rep) / s / "result.json")["arms"]
            c = {k: checkpoint_value(carms[k]) for k in ("random_llm_start","tpe_llm_start","scalar","financial")}
            r = {k: checkpoint_value(rarms[k]) for k in ARMS}
            paired = [r["scalar"], r["tpe_random_start"], c["scalar"], c["tpe_llm_start"]]
            combined = None if None in paired else ((paired[0]-paired[1])+(paired[2]-paired[3]))/2e6
            row = dict(repetition=rep, portfolio=s, primary_pair=rep in PRIMARY, random_best_millionths=r,
                       claude_best_millionths=c, equally_weighted_scalar_minus_tpe=combined)
            rows.append(row)
            print(f"{rep} {s}: random-opening best net Sharpe " + ", ".join(
                f"{name}={n/1e6:.6f}" if n is not None else f"{name}=undefined" for name,n in r.items()))
    return {"repetitions": list(range(1,7)), "new_repetitions": list(REPS), "new_responses": calls,
            "new_usd": round(total,6), "new_maximum_usd": CAP_USD*len(REPS), "rows": rows}


def stop(root):
    batch = root / SERIES
    if not (batch / "analysis_plan.json").is_file():
        raise ValueError("This batch has not been frozen")
    (batch / "STOP").touch()
    for rep in REPS:
        folder = root / ARCHIVE / block(rep)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "STOP").touch()
    print("Stop requested; the active dispatch can finish.")


def run(root, evaluator, *, freeze_only=False, resume=False):
    folder = root / SERIES
    with followon.repetition_lock(folder):
        verified = verify_environment(root, evaluator)
        record_plan(root, evaluator, verified)
        if freeze_only:
            print("Frozen the random seeds, prompt versions and four-arm allocations for all five repetitions. No API calls.")
            return
        if resume:
            for marker in [folder / "STOP", *(root / ARCHIVE / block(r) / "STOP" for r in REPS)]:
                marker.unlink(missing_ok=True)
        for rep in REPS:
            destination = root / ARCHIVE / block(rep)
            with followon.repetition_lock(destination):
                freeze = recovery.read(destination / f"repetition_{rep:02d}_freeze.json")
                engine = engine_for(rep)
                for s in followon.STRATEGIES:
                    if (folder / "STOP").exists() or (destination / "STOP").exists():
                        raise SystemExit("Graceful stop. Resume only when intended.")
                    print(f"Random opening, repetition {rep}, {s}; four arms, USD {CAP_USD / 2:g} ceiling.", flush=True)
                    adapter = recoverable_live.pinned_adapter(destination,s)
                    result = engine.run_portfolio(destination, s, evaluator, adapter, freeze)
                    print(f"Completed {rep} {s}: {result['external_model_calls']} calls, USD {result['api_usage']['usd']:.6f}", flush=True)
        report = collect(root)
        original.require_same(folder / "search_results.json", report)
        print(f"All five additional random openings complete; {report['new_responses']} responses, USD {report['new_usd']:.6f}.")
        print(folder / "search_results.json")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    for flag in ("check","freeze","paid","stop"):
        g.add_argument(f"--{flag}", action="store_true")
    p.add_argument("--resume-after-stop", action="store_true")
    args = p.parse_args(argv)
    if args.resume_after_stop and not args.paid:
        p.error("--resume-after-stop requires --paid")
    if args.paid and not os.environ.get("ANTHROPIC_API_KEY"):
        p.error("ANTHROPIC_API_KEY is missing in this terminal")
    root = Path(__file__).resolve().parents[3]
    if args.stop:
        stop(root)
    else:
        evaluator = table.open_table(root)
        if args.check:
            ensure_unclaimed(root)
            verified = verify_environment(root,evaluator)
            historical_inputs(root)
            print(f"Preflight passed; {verified} historical continuation requests matched. No API calls.")
        else:
            run(root, evaluator, freeze_only=args.freeze, resume=args.resume_after_stop)


if __name__ == "__main__":
    main()
