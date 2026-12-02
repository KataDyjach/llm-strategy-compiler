"""Compare OpenAI and Claude continuations from the same archived random opening."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random

from llm_pipeline.stage3_search.evaluator import search
from llm_pipeline.stage3_search.v46 import runner as protocol
from . import followon, new_prompt, openai_calls, random_financial, random_opening_source, recoverable_live, recovery, table
from .run import require_same

ARMS = ("scalar", "financial")
OFFLINE_ARCHIVE = Path("results/stage3/openai_comparison_offline_20261130")
LIVE_ARCHIVE = Path("results/stage3/openai_comparison_live_20261130")
OFFLINE_SETTINGS = openai_calls.OpenAISettings("gpt-5.4-2026-03-05", "medium", 16000, 2.5, 0.25, 15)


class ScriptedResponses:
    """Generate a local Responses-format fixture from exactly the visible user message."""
    offline_only = True

    def __init__(self, strategy, repetition):
        self.script = followon.ScriptedProvider(strategy, repetition, "random")

    def send(self, payload):
        body = payload["input"][0]["content"].encode("utf-8")
        text, _, _ = self.script.send(body)
        digest = hashlib.sha256(body).hexdigest()
        return {"id": f"resp_offline_{digest}", "model": payload["model"], "object": "response",
                "status": "completed", "output": [{"type": "message", "role": "assistant", "status": "completed",
                                                   "content": [{"type": "output_text", "text": text}]}],
                "usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0,
                          "input_tokens_details": {"cached_tokens": 0}, "output_tokens_details": {"reasoning_tokens": 0}}}


def prepare_sources(source, financial_source, repetition, evaluator):
    """Bind both source archives and verify both first requests before any dispatch."""
    source_freeze, portfolios = random_opening_source.load_source(source, repetition, evaluator)
    freeze_name = f"repetition_{repetition:02d}_freeze.json"
    source_sha = followon.file_digest(source / freeze_name)
    financial_freeze = recovery.read(financial_source / freeze_name)
    require = random_opening_source.require_fields
    require(financial_freeze, {"offline": False, "repetition": repetition, "source_freeze_sha256": source_sha,
                               "arms": ["financial"], "table_version": evaluator.version}, "Claude financial freeze")
    pins = {"scalar_freeze_sha256": source_sha, "financial_freeze_sha256": followon.file_digest(financial_source / freeze_name)}
    builders = {}
    for strategy, (meta, opening) in portfolios.items():
        rich_dir = financial_source / strategy
        recovery.verify_pin(rich_dir)
        require(recovery.read(rich_dir / "manifest.json"),
                {"source_manifest_sha256": source_freeze["portfolio_manifest_sha256"][strategy], "offline": False,
                 "strategy": strategy, "opening_id": opening["opening_id"], "opening_digest": opening["digest"],
                 "prompt_version": meta["prompt_version"], "model": meta["model"]}, "Claude financial manifest")
        rich_result = recovery.read(rich_dir / "result.json")
        require(rich_result, {"opening_id": opening["opening_id"], "opening_digest": opening["digest"],
                              "repetition": repetition}, "Claude financial result")
        if rich_result["arms"]["financial"]["slots"] != search.CAP:
            raise ValueError(f"Claude financial search is incomplete for {strategy}")
        builders[strategy] = arm_builders(strategy, meta, opening, evaluator)
        next_trial = len(opening["rows"]) + 1
        pins[strategy] = {"opening_id": opening["opening_id"], "opening_digest": opening["digest"],
                          "settings_order_seed": meta["seeds"]["settings_order"], "dispatch_seed": meta["seeds"]["dispatch"]}
        for arm, parent in zip(ARMS, (source, financial_source), strict=True):
            name = f"{arm}_{next_trial:03d}.json"
            row_dir = parent / strategy
            _, original_digest = recovery.bind(row_dir, name)
            if builders[strategy][arm]([]) != (row_dir / "requests" / name).read_bytes():
                raise ValueError(f"First {strategy} {arm} request differs from Claude's original request")
            pins[strategy][arm + "_first_request_sha256"] = original_digest
    return portfolios, pins, builders


def arm_builders(strategy, meta, opening, evaluator):
    start, financial = random_financial.request_builder(strategy, meta, opening, evaluator)
    block = meta["block"]
    def scalar(rows):
        history = followon.observation_list(strategy, block, rows, "shown")
        return new_prompt.build_request(strategy, block, "scalar", start, history, meta["seeds"]["settings_order"])
    return {"scalar": scalar, "financial": financial}


def run_comparison(source, financial_source, destination, repetition, evaluator, settings, ceiling_usd, *,
                   paid=False, adapter_for=None):
    """Evaluate only the two new OpenAI arms for each portfolio. A second call resumes the same archive."""
    if type(repetition) is not int or repetition < 2 or not math.isfinite(ceiling_usd) or ceiling_usd <= 0:
        raise ValueError("Expected a repetition of at least 2 and a positive finite spending ceiling")
    if paid and adapter_for is not None:
        raise ValueError("A paid comparison requires the live OpenAI provider")
    source, financial_source, destination = (Path(p).resolve() for p in (source, financial_source, destination))
    for prior in (source, financial_source):
        if prior == destination or prior in destination.parents or destination in prior.parents:
            raise ValueError("Source and destination archives must be separate")
    portfolios, pins, builders = prepare_sources(source, financial_source, repetition, evaluator)
    files = (Path(__file__), Path(openai_calls.__file__), Path(random_financial.__file__), Path(random_opening_source.__file__))
    freeze = {"repetition": repetition, "opening": "random", "openings_and_comparators": pins, "arms": list(ARMS),
              "strategies": list(followon.STRATEGIES), "offline": not paid, "provider": "OpenAI Responses",
              "settings": settings.as_dict(), "usd_ceiling_both_portfolios": ceiling_usd,
              "table": evaluator.version, "prompt": new_prompt.VERSION, "cap": search.CAP,
              "role": "exploratory matched continuation" if paid else "software rehearsal",
              "endpoint": "highest finite search-period net Sharpe through trial 64",
              "sources": {p.name: followon.file_digest(p) for p in files}}
    with followon.repetition_lock(destination):
        require_same(destination / "freeze.json", freeze)
        results = {}
        for strategy, (meta, opening) in portfolios.items():
            folder = destination / strategy
            folder.mkdir(exist_ok=True)
            require_same(folder / "opening.json", opening)
            adapter = None if paid else (adapter_for(strategy) if adapter_for else ScriptedResponses(strategy, repetition))
            calls = openai_calls.OpenAICalls(folder, settings, ceiling_usd / len(portfolios), paid=paid, adapter=adapter,
                                             stop_path=destination / "STOP")
            order = list(ARMS)
            random.Random(meta["seeds"]["dispatch"]).shuffle(order)
            histories = {arm: [] for arm in ARMS}
            result_path = folder / "result.json"
            for trial in range(len(opening["rows"]) + 1, search.CAP + 1):
                for arm in order:
                    if (result_path.exists() or (folder / f"{arm}.json").exists()) and not calls.has_receipt(arm, trial):
                        raise RuntimeError(f"Completed {strategy}/{arm} archive missing trial {trial} receipt")
                    body = builders[strategy][arm](histories[arm])
                    text = calls.call(arm, body, trial)
                    parsed = protocol.parse_reply(text, "object")
                    proposal = parsed.value if parsed.status == "ok" else None
                    histories[arm].append(followon.score_row(strategy, trial, proposal, "continuation", evaluator))
                print(f"{strategy}: both OpenAI continuations completed trial {trial}", flush=True)
            summaries = {}
            for arm, continuation in histories.items():
                rows = opening["rows"] + continuation
                require_same(folder / f"{arm}.json", {"opening_id": opening["opening_id"],
                             "opening_digest": opening["digest"], "rows": rows})
                summaries[arm] = search.summary(rows)
            usage = calls.summary()
            if set(usage["arms"]) != set(ARMS) or any(usage["arms"][a]["calls"] != len(histories[a]) for a in ARMS):
                raise RuntimeError(f"Unexpected receipts for {strategy}")
            result = {"strategy": strategy, "repetition": repetition, "arms": summaries, "opening_digest": opening["digest"],
                      "offline": not paid, "external_model_calls": usage["calls"] if paid else 0,
                      "api_usage" if paid else "scripted_usage": usage}
            require_same(result_path, result)
            results[strategy] = result
        return results


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repetition", type=int, required=True)
    p.add_argument("--paid", action="store_true")
    p.add_argument("--preset", choices=("gpt54-medium",), help="GPT-5.4 snapshot, medium reasoning, 16k cap, standard text rates")
    p.add_argument("--model")
    p.add_argument("--reasoning-effort")
    p.add_argument("--max-output-tokens", type=int)
    p.add_argument("--input-usd-per-million", type=float)
    p.add_argument("--cached-input-usd-per-million", type=float)
    p.add_argument("--output-usd-per-million", type=float)
    p.add_argument("--max-usd", type=float, help="Combined ceiling, split equally between portfolios")
    a = p.parse_args(argv)
    if a.repetition < 2 or (a.max_usd is not None and (not math.isfinite(a.max_usd) or a.max_usd <= 0)):
        p.error("Choose repetition 2 or later and a positive finite ceiling")
    rates = (a.input_usd_per_million, a.cached_input_usd_per_million, a.output_usd_per_million)
    has_overrides = any(x is not None for x in (a.model, a.reasoning_effort, a.max_output_tokens, *rates))
    if a.preset and has_overrides:
        p.error("Use the preset or custom model settings, one per run")
    if a.paid:
        if not os.environ.get("OPENAI_API_KEY") or a.max_usd is None:
            p.error("Paid calls require OPENAI_API_KEY and an explicit --max-usd")
        if not a.preset and (not a.model or not a.reasoning_effort or any(r is None for r in rates)):
            p.error("Choose --preset gpt54-medium or specify the model, reasoning effort and all three token rates")
    defaults = OFFLINE_SETTINGS
    settings = openai_calls.OpenAISettings(a.model or defaults.model, a.reasoning_effort or defaults.reasoning_effort,
                                           a.max_output_tokens if a.max_output_tokens is not None else defaults.max_output_tokens,
                                           rates[0] if rates[0] is not None else defaults.input_usd_per_million,
                                           rates[1] if rates[1] is not None else defaults.cached_input_usd_per_million,
                                           rates[2] if rates[2] is not None else defaults.output_usd_per_million)
    project = Path(__file__).resolve().parents[3]
    block = Path(f"rep_{a.repetition:03d}") / "random"
    dest = project / (LIVE_ARCHIVE if a.paid else OFFLINE_ARCHIVE) / settings.model / block
    results = run_comparison(project / recoverable_live.LIVE_ARCHIVE / block, project / random_financial.LIVE_ARCHIVE / block,
                             dest, a.repetition, table.open_table(project), settings, a.max_usd or 10., paid=a.paid)
    print(json.dumps({"archive": str(dest), "external_model_calls": sum(r["external_model_calls"] for r in results.values()),
                      "estimated_usd": sum(r.get("api_usage", {}).get("usd", 0) for r in results.values())}))


if __name__ == "__main__":
    main()
