"""Complete the financial-feedback arm of an archived three-arm random start."""
import argparse
from functools import lru_cache
import json
import math
import os
from pathlib import Path

from llm_pipeline.stage3_search.evaluator import search
from llm_pipeline.stage3_search.v46 import runner as protocol

from . import calls, followon, new_prompt, random_opening_source, recoverable_live, recovery, rich, table
from .run import require_same

LIVE_ARCHIVE = Path("results/stage3/random_financial_live_20261130")
OFFLINE_ARCHIVE = Path("results/stage3/random_financial_offline_20261130")
REPORT_FIELDS = {
    "annualized_gross_mean_excess_return", "annualized_trading_cost_per_dollar_of_fixed_capital",
    "annualized_net_volatility",
}


def check_first_request(source, strategy, block, observations, seed, financial_body):
    trial = len(observations) + 1
    prior = (source / strategy / "requests" / f"scalar_{trial:03d}.json").read_bytes()
    scalar = new_prompt.build_request(strategy, block, "scalar", observations, [], seed)
    if scalar != prior:
        raise ValueError(f"Archived {strategy} first scalar request differs from the reconstructed opening")
    stripped = json.loads(financial_body)
    if stripped.pop("feedback_fields", None) != rich.REPORT_DEFINITION:
        raise ValueError("Financial feedback definition differs from the original treatment")
    for row in stripped["history"]:
        if "score" in row and set(row.pop("financial_report", {})) != REPORT_FIELDS:
            raise ValueError("Expected the agreed three financial fields for each scored opening trial")
    if stripped != json.loads(prior):
        raise ValueError("Financial and archived scalar requests differ outside the financial treatment")


def request_builder(strategy, meta, opening, evaluator):
    block = meta["block"]
    seed = meta["seeds"]["settings_order"]
    observations = followon.observation_list(strategy, block, opening["rows"], "opening")

    @lru_cache(maxsize=search.CAP)
    def lookup(items):
        return evaluator.private_record(strategy, dict(items))

    def build(rows):
        history = followon.observation_list(strategy, block, rows, "shown")
        return new_prompt.build_request(strategy, block, "financial", observations, history, seed,
                                        lookup_record=lambda config: lookup(tuple(sorted(config.items()))))
    return observations, build


def freeze_extension(source, folder, repetition, source_freeze, portfolios, ceiling_usd, paid):
    source_name = f"repetition_{repetition:02d}_freeze.json"
    source_digest = followon.file_digest(source / source_name)
    own_files = (Path(__file__), Path(random_opening_source.__file__), Path(recoverable_live.__file__), Path(recovery.__file__))
    extra_sources = {p.name: followon.file_digest(p) for p in own_files}
    manifests = {}
    for strategy, (meta, opening) in portfolios.items():
        path = folder / strategy / "manifest.json"
        path.parent.mkdir(exist_ok=True)
        manifest = {**meta, "arms": ["financial"], "offline": not paid,
                    "adapter": "Claude Messages API" if paid else "local scripted replies",
                    "source_purpose": meta["purpose"], "purpose": "later-collected financial continuation" if paid else "offline rehearsal",
                    "excluded_from_production": True, "accounting_ceiling_per_portfolio": ceiling_usd / len(portfolios),
                    "opening_id": opening["opening_id"], "opening_digest": opening["digest"],
                    "source_freeze_sha256": source_digest,
                    "source_manifest_sha256": source_freeze["portfolio_manifest_sha256"][strategy],
                    "extension_sources": extra_sources}
        require_same(path, manifest)
        manifests[strategy] = followon.file_digest(path)
    freeze = {**source_freeze, "arms": ["financial"], "source_arms": source_freeze["arms"],
              "source_protocol_role": source_freeze["protocol_role"], "source_freeze_sha256": source_digest,
              "protocol_role": "later-collected financial continuation" if paid else "offline rehearsal",
              "excluded_from_production": True, "accounting_ceiling_usd": ceiling_usd,
              "offline": not paid, "portfolio_manifest_sha256": manifests}
    require_same(folder / source_name, freeze)


def run_extension(source_folder, destination_folder, repetition, evaluator, ceiling_usd, *, paid=False, adapter_for=None):
    """Verify both openings before any dispatch, then run only their financial continuations."""
    if type(repetition) is not int or repetition < 2 or not math.isfinite(ceiling_usd) or ceiling_usd <= 0:
        raise ValueError("Choose repetition 2 or later and a positive finite budget")
    if paid and adapter_for is not None:
        raise ValueError("Live runs require the pinned journaled adapter")
    source = Path(source_folder).resolve()
    folder = Path(destination_folder).resolve()
    if source == folder or source in folder.parents or folder in source.parents:
        raise ValueError("Source and destination archives must be separate")
    source_freeze, portfolios = random_opening_source.load_source(source, repetition, evaluator)
    if set(portfolios) != set(followon.STRATEGIES):
        raise ValueError("Both source portfolios are required")
    builders = {}
    for strategy, (meta, opening) in portfolios.items():
        observations, build = request_builder(strategy, meta, opening, evaluator)
        check_first_request(source, strategy, meta["block"], observations, meta["seeds"]["settings_order"], build([]))
        builders[strategy] = build
    with followon.repetition_lock(folder):
        freeze_extension(source, folder, repetition, source_freeze, portfolios, ceiling_usd, paid)
        results = {}
        for strategy in followon.STRATEGIES:
            directory = folder / strategy
            if paid:
                adapter = recoverable_live.pinned_adapter(folder, strategy)
            else:
                adapter = adapter_for(strategy) if adapter_for else followon.ScriptedProvider(strategy, repetition, "random")
                if getattr(adapter, "offline_only", None) is not True:
                    raise ValueError("Offline runs require an explicitly offline adapter")
            client = calls.PilotCalls(directory, adapter, ceiling_usd / len(portfolios), stop_path=folder / "STOP")
            _, opening = portfolios[strategy]
            rows = []
            completed = (directory / "result.json").exists() or (directory / "financial.json").exists()
            for trial in range(len(opening["rows"]) + 1, search.CAP + 1):
                if completed and not (directory / "replies" / f"financial_{trial:03d}.json").is_file():
                    raise RuntimeError(f"Completed archive missing {strategy} financial reply for trial {trial}")
                body = builders[strategy](rows)
                text, _ = client.call("financial", body, trial)
                parsed = protocol.parse_reply(text, "object")
                proposal = parsed.value if parsed.status == "ok" else None
                rows.append(followon.score_row(strategy, trial, proposal, "continuation", evaluator))
                print(f"{strategy} financial continuation completed trial {trial}", flush=True)
            history = opening["rows"] + rows
            require_same(directory / "financial.json", {"opening_digest": opening["digest"], "opening_id": opening["opening_id"], "rows": history})
            usage = client.summary()
            if set(usage["arms"]) != {"financial"} or usage["calls"] != len(rows):
                raise ValueError("Unexpected arm or trial count in continuation receipts")
            result = {"repetition": repetition, "arms": {"financial": search.summary(history)}, "excluded_from_production": True,
                      "opening_trials": len(opening["rows"]), "opening_finite": search.finite(opening["rows"]),
                      "opening_digest": opening["digest"], "opening_id": opening["opening_id"], "external_model_calls": usage["calls"] if paid else 0}
            if paid:
                result["api_usage"] = usage
            else:
                result.update(simulated_usage=usage, actual_api_cost_usd=0)
            require_same(directory / "result.json", result)
            results[strategy] = result
        return results


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repetition", required=True, type=int)
    p.add_argument("--paid", action="store_true", help="Dispatch only the missing financial-feedback continuations of both portfolios.")
    p.add_argument("--max-usd", type=float, help="Additional budget across both portfolios, split equally; required for --paid.")
    args = p.parse_args(argv)
    if args.paid and (args.max_usd is None or not os.environ.get("ANTHROPIC_API_KEY")):
        p.error("Paid dispatch requires --max-usd and ANTHROPIC_API_KEY")
    ceiling = args.max_usd if args.max_usd is not None else 10.0
    if args.repetition < 2 or not math.isfinite(ceiling) or ceiling <= 0:
        p.error("Expected repetition 2 or later and a positive finite budget")
    project = Path(__file__).resolve().parents[3]
    block = Path(f"rep_{args.repetition:03d}") / "random"
    folder = project / (LIVE_ARCHIVE if args.paid else OFFLINE_ARCHIVE) / block
    output = run_extension(project / recoverable_live.LIVE_ARCHIVE / block, folder, args.repetition,
                           table.open_table(project), ceiling, paid=args.paid)
    print(json.dumps({"archive": str(folder), "external_model_calls": sum(r["external_model_calls"] for r in output.values()),
                      "estimated_usd": sum(r.get("api_usage", {}).get("usd", 0) for r in output.values())}))


if __name__ == "__main__":
    main()
