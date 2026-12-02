"""Acceptance tests of the expanded report and its model-visible information boundary."""
import json
import math
import statistics
from dataclasses import replace

import pytest

from llm_pipeline.stage3_search.v46 import runner
from fixtures import BLOCK, SEED, opening

from . import rich


def make_row():
    gross = [-0.02, 0.01] * 38
    trading = [0.1, 0.7] * 38
    cost = [0.00189 * amount for amount in trading]
    net = [g - c for g, c in zip(gross, cost)]
    score = round(math.sqrt(12) * statistics.mean(net) / statistics.stdev(net) * 1_000_000)
    return {"config": {"factors": 3}, "score_millionths": score, "error": None,
            "private": {"first_month": "2006-08", "scored_from": 12, "scored_months": 76,
                        "series": {"gross": [300] * 12 + gross, "trade": [200] * 12 + trading},
                        "for_researcher_only": "PRIVATE-MARKER"}}


def test_report_financial_units_and_calendar():
    reported = rich.financial_report(make_row())
    expected_vol = math.sqrt(12 * 76 / 75) * (0.03 - 0.00189 * 0.6) / 2
    assert reported == {"annualized_gross_mean_excess_return": "-0.060000",
                        "annualized_trading_cost_per_dollar_of_fixed_capital": "0.009072",
                        "annualized_net_volatility": f"{expected_vol:.6f}"}


@pytest.mark.parametrize("strategy", ["spread", "tangency"])
def test_same_public_history_plus_three_diagnostics(strategy):
    record = make_row()
    score = record["score_millionths"]
    op = [replace(o, score_millionths=score) if o.error is None else o for o in opening(strategy)]
    body = runner.build_request(strategy, BLOCK, "shown", op, [], SEED)
    calls = []

    def lookup(cfg):
        calls.append(cfg)
        return {**record, "config": cfg}

    result = rich.rich_request(body, lookup)
    assert b"PRIVATE-MARKER" not in result
    rendered = json.loads(result)
    before = json.loads(body)
    assert calls == [r["proposal"] for r in before["history"] if "score" in r]
    assert len(calls) == 8
    assert rendered.pop("feedback_fields") == rich.REPORT_DEFINITION
    for row in rendered["history"]:
        if "score" in row:
            assert row.pop("financial_report") == rich.financial_report(record)
    assert rendered == before


@pytest.mark.parametrize("change", ["score", "calendar", "count", "length", "trade", "failure"])
def test_refuses_invalid_monthly_records(change):
    r = make_row()
    if change == "score": r["score_millionths"] += 1
    if change == "calendar": r["private"]["first_month"] = "2015-01"
    if change == "count": r["private"]["scored_months"] = 75
    if change == "length": r["private"]["series"]["gross"].append(0.0)
    if change == "trade": r["private"]["series"]["trade"][-1] = -0.1
    if change == "failure": r["error"] = "FIT_FAILED"
    with pytest.raises(ValueError):
        rich.financial_report(r)


def test_financial_fields_unavailable_before_fork_or_in_withheld_arm():
    for mode, op in [("opening", []), ("withheld", opening("spread"))]:
        body = runner.build_request("spread", BLOCK, mode, op, [], SEED)
        with pytest.raises(ValueError, match="scored continuation"):
            rich.rich_request(body, lambda cfg: pytest.fail("ineligible lookup"))


def test_wrong_proposal_or_score_cannot_supply_diagnostics():
    record = make_row()
    for cfg, score in [({"factors": 4}, record["score_millionths"]), ({"factors": 3}, record["score_millionths"] + 1)]:
        body = json.dumps({"history": [{"proposal": cfg, "score": f"{score/1e6:.6f}"}]}).encode()
        with pytest.raises(ValueError, match="does not match"):
            rich.rich_request(body, lambda cfg: record)
