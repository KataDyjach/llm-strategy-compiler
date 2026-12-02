"""Development-only exercise with fictional returns, scripted replies and two published reference lookups."""
import json
import math
import statistics
import tempfile
from pathlib import Path

from llm_pipeline.stage3_search.evaluator.validate_reference import ref_config
from llm_pipeline.stage3_search.evaluator import catalogue
from llm_pipeline.stage3_search.v46 import runner
from fixtures import config as proposal

from .rich import financial_report
from .run import run_pilot, save_json
from .table import open_table


class ScriptedReplies:
    def __init__(self, strategy, topup=False):
        self.strategy = strategy
        self.topup = topup
        self.calls = 0

    def send(self, body):
        self.calls += 1
        req = json.loads(body)
        trial = req["slots_used"] + 1
        if req["request"].startswith("Submit exactly"):
            width = int(req["request"].split()[2])
            response = [proposal(self.strategy, i) for i in range(trial, trial + width)]
            if self.topup and trial == 1:
                response[3] = None
        else:
            # Make the two scripted histories distinguishable to detect cross-arm leakage.
            index = ((trial - 1 + (8 if "feedback_fields" in req else 0)) % 64) + 1
            response = proposal(self.strategy, index)
        text = json.dumps(response)
        return text, {"id": f"offline-{self.calls}", "content": [{"type": "text", "text": text}]}, {"input_tokens": 0, "output_tokens": 0}


class FictionalMarket:
    version = "offline-fictional-monthly-v1"

    def private_record(self, strategy, config):
        gross = [-0.014 + 0.0003 * config["factors"], 0.02 + 0.002 * config["smoothing"]] * 38
        trade = [0.21, 0.17 + 0.01 * config["factors"]] * 38
        net = [g - 0.00189 * t for g, t in zip(gross, trade)]
        units = round(math.sqrt(12) * statistics.mean(net) / statistics.stdev(net) * 1_000_000)
        return {"config": config, "score_millionths": units, "error": None,
                "private": {"first_month": "2006-08", "scored_from": 12, "scored_months": 76,
                            "series": {"gross": [42] * 12 + gross, "trade": [32] * 12 + trade}}}

    def __call__(self, strategy, config):
        return self.private_record(strategy, config)["score_millionths"], None


def check(portfolio):
    root = Path(__file__).resolve().parents[3]
    real = open_table(root)
    out = root / "results/stage3/financial_feedback_cost_pilot_20261127/offline"
    out.mkdir(parents=True, exist_ok=True)
    strategies = ("spread", "tangency") if portfolio == "both" else (portfolio,)
    for strategy in strategies:
        config = catalogue.canonical(strategy, ref_config(strategy, 5, 0))
        score, error = real(strategy, config)
        expected = {"spread": 624724, "tangency": 568373}[strategy]
        if error is not None or score != expected:
            raise ValueError(f"Reference score mismatch: {strategy}")
        reference_report = financial_report(real.private_record(strategy, config))
        with tempfile.TemporaryDirectory(prefix="stage3_offline_") as tmp:
            directory = Path(tmp)
            adapter = ScriptedReplies(strategy)
            run = run_pilot(directory, strategy, FictionalMarket(), adapter, 1)
            if adapter.calls != 113 or any(value["slots"] != 64 for value in run["arms"].values()):
                raise RuntimeError("Offline four-arm pilot failed its trial or request accounting")
            for arm in ("scalar", "financial"):
                preview = (directory / f"requests/{arm}_009.json").read_bytes()
                (out / f"{strategy}_{arm}_trial09_synthetic.json").write_bytes(preview)
        evidence = {"portfolio": strategy, "offline_only": True, "provider_calls": 0, "usd": 0,
                    "scripted_requests": adapter.calls, "trials_by_arm": {k: v["slots"] for k,v in run["arms"].items()},
                    "reference_net_sharpe": runner.pc.score_text(score), "reference_financial_fields": reference_report,
                    "table": real.version}
        save_json(out / f"{strategy}_checks.json", evidence)
        print(json.dumps(evidence), flush=True)
