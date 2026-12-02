"""Worked synthetic requests for the November 28 shared-opening prompt."""
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest

from . import new_prompt
from .test_rich import make_row
from fixtures import BLOCK, SEED, result


def examples(strategy):
    record = make_row()
    score = record["score_millionths"]
    opening = [
        replace(result(strategy, "opening", i), score_millionths=score)
        for i in range(1, 10)
    ]
    opening[3] = replace(opening[3], score_millionths=None, error="FIT_FAILED")
    followup = [
        replace(result(strategy, "shown", i), score_millionths=score)
        for i in range(10, 64)
    ]
    def render(mode, start, history):
        lookup = (lambda cfg: {**record, "config": cfg}) if mode == "financial" else None
        return new_prompt.build_request(strategy, BLOCK, mode, start, history, SEED, lookup_record=lookup)
    return {
        "opening_001": render("opening", [], []),
        "opening_009": render("opening", opening[:8], []),
        "scalar_010": render("scalar", opening, []),
        "financial_010": render("financial", opening, []),
        "withheld_010": render("withheld", opening, []),
        "scalar_064": render("scalar", opening, followup),
        "financial_064": render("financial", opening, followup),
    }


@pytest.mark.parametrize("strategy", ["spread", "tangency"])
def test_exact_worked_requests(strategy):
    fixed = json.loads(Path(__file__).with_name("new_prompt_request_sha256.json").read_text())
    actual = examples(strategy)
    assert {name: hashlib.sha256(body).hexdigest() for name, body in actual.items()} == fixed[strategy]


@pytest.mark.parametrize("strategy", ["spread", "tangency"])
def test_opening_replacement_failure_and_expanded_isolation(strategy):
    requests = {key: json.loads(value) for key, value in examples(strategy).items()}
    opening = requests["opening_001"]
    assert opening["history"] == []
    assert opening["request"].startswith("Submit exactly 8 configurations as one JSON array")
    replacement = requests["opening_009"]
    assert replacement["request"].startswith("Submit exactly 1 configuration as one JSON array")
    assert [r["slot"] for r in replacement["history"]] == [1, 2, 3, 5, 6, 7, 8]
    assert all(r["status"] == "EVALUATED" and "score" not in r for r in replacement["history"])
    assert set(replacement) == set(opening)
    withheld = requests["withheld_010"]
    assert "EVALUATED" in withheld["request"] and "feedback_fields" not in withheld
    assert all("score" not in row for row in withheld["history"])
    for trial in ["010", "064"]:
        scalar = requests["scalar_" + trial]
        expanded = requests["financial_" + trial]
        assert "EVALUATED" not in scalar["request"]
        assert "EVALUATED" not in expanded["request"]
        assert [r["slot"] for r in scalar["history"]] == list(range(1, int(trial)))
        assert expanded.pop("feedback_fields")
        for r in expanded["history"]:
            if r["slot"] == 4:
                assert r["error"] == "FIT_FAILED" and "financial_report" not in r
            else:
                assert set(r.pop("financial_report")) == {
                    "annualized_gross_mean_excess_return",
                    "annualized_trading_cost_per_dollar_of_fixed_capital",
                    "annualized_net_volatility",
                }
        assert expanded == scalar
    settings = {s["name"]: s for s in opening["settings"]}
    divisors = {v["value"]: v["meaning"] for v in settings["return_scaling"]["values"]}
    assert all(term in divisors["historical_volatility"] for term in ("24 calendar months", "12 observed", "0.01", "total returns"))
    assert "duration-matched Treasury" in opening["trading"] and "previous holding of zero" in opening["trading"]
    if strategy == "spread":
        assert "last month's long or short target" in settings["retention_buffer"]["description"]
        assert "no separate target" in opening["strategy"]
    else:
        assert "alpha contribution" in settings["factor_mean"]["description"]
        assert "1% predicted monthly volatility" in opening["strategy"]


def test_rejects_cross_block_or_out_of_condition_record_access():
    foreign = replace(result("spread", "opening", 1), block="another block")
    with pytest.raises(ValueError, match="ownership"):
        new_prompt.build_request("spread", BLOCK, "opening", [foreign] * 8, [], SEED)
    with pytest.raises(ValueError, match="record lookup"):
        new_prompt.build_request("spread", BLOCK, "scalar", [], [], SEED, lookup_record=lambda cfg: {})
    with pytest.raises(ValueError, match="record lookup"):
        new_prompt.build_request("spread", BLOCK, "financial", [], [], SEED)
