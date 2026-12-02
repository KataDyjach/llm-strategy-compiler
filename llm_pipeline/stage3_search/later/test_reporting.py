"""Hand-calculated checks of later-period reporting, including paired calendar resampling."""
import json
import math
import statistics

import numpy as np
import pytest

from llm_pipeline.stage3_search.later import reporting


def make_rows():
    rows = []
    for i, m in enumerate(reporting.MONTHS):
        gross = (.02, -.01, .03, .04, -.02)[i % 5]
        rows.append(dict(month=m, gross=gross, trade=.5, trade_scaled=.75, exposure=2.,
                         n_eligible=10, n_held=8, concentration=.2))
    return rows


def test_performance_and_fixed_holdings_repricing():
    rows = make_rows()
    rows[0].update(exposure=0, n_held=0, concentration=None, gross=0, trade=3)
    d = reporting.summarize(rows)
    net = [r["gross"] - .00189 * r["trade"] for r in rows]
    scaled = [r["gross"] - .00189 * r["trade_scaled"] for r in rows]
    gross = [r["gross"] for r in rows]
    expected = math.sqrt(12) * statistics.mean(net) / statistics.stdev(net)
    assert d["net"]["sharpe"] == pytest.approx(expected)
    assert d["net"]["annual_mean"] == pytest.approx(12 * statistics.mean(net))
    assert d["gross"]["annual_volatility"] == pytest.approx(math.sqrt(12) * statistics.stdev(gross))
    assert d["mean_monthly_turnover"] == .25 and d["undefined_turnover_months"] == 1
    assert d["mean_fraction_of_eligible_held"] == pytest.approx(.8 * 79/80)
    assert d["mean_largest_absolute_holding_share"] == pytest.approx(.2)
    assert d["sharpe_by_cost_basis_and_volatility"]["scaled_gross_sd"] == pytest.approx(
        math.sqrt(12) * statistics.mean(scaled) / statistics.stdev(gross))
    assert d["net_returns_by_one_way_cost_bps"]["0"] == d["gross"]
    assert d["net_returns_by_one_way_cost_bps"]["37.8"]["annual_mean"] == pytest.approx(
        d["gross"]["annual_mean"] - 2 * d["annual_cost_per_dollar"])
    assert d["breach_count"] == 0 and d["losses_at_least_one_dollar"] == []
    json.dumps(d, allow_nan=False)


def test_additive_drawdown_and_inclusive_capital_breach():
    rows = make_rows()
    for r in rows:
        r.update(gross=0, trade=0.)
    rows[0].update(gross=.03)
    rows[1].update(gross=-.05)
    rows[2].update(gross=-1., exposure=4.)
    d = reporting.summarize(rows)
    assert d["maximum_additive_drawdown"] == dict(depth=pytest.approx(1.05), peak_month="2014-01", trough_month="2014-03")
    assert d["worst_month"] == dict(month="2014-03", net_return=-1., gross_dollar_leverage=4.)
    assert d["breach_count"] == 1 and d["losses_at_least_one_dollar"] == [d["worst_month"]]
    rows[0].update(gross=-.01)
    assert reporting.summarize(rows)["maximum_additive_drawdown"]["peak_month"] == "2013-12"


def test_calendar_and_undefined_statistics():
    rows = make_rows()
    with pytest.raises(ValueError, match="January"):
        reporting.summarize(rows[:-1])
    wrong = [dict(x) for x in rows]
    wrong[1]["month"] = wrong[0]["month"]
    with pytest.raises(ValueError, match="January"):
        reporting.paired_intervals({"same length": wrong}, [], seed=99)
    for row in rows:
        row.update(gross=.1, trade=0., trade_scaled=0.)
    summary = reporting.summarize(rows)
    assert summary["net"]["sharpe"] is None and summary["net"]["annual_volatility"] == 0.
    assert summary["maximum_additive_drawdown"]["depth"] == 0.
    result = reporting.paired_intervals({"A":rows, "B":rows}, [("A","B")], seed=99, draws=30)
    for block in result["blocks"].values():
        pair = block["paired"][0]["difference"]
        assert pair["net_sharpe"] == dict(estimate=None, lower=None, upper=None, valid_draws=0, undefined_draws=30)
        assert pair["net_annual_mean"]["lower"] == pair["net_annual_mean"]["upper"] == 0.
    json.dumps(result, allow_nan=False)


def test_identical_month_indices_and_known_paired_gain():
    rows = make_rows()
    shifted = [dict(r, gross=r["gross"] + .005) for r in rows]
    samples = {"original": rows, "duplicate": rows, "shifted": shifted}
    pairs = [("original","duplicate"), ("shifted","original")]
    result = reporting.paired_intervals(samples, pairs, seed=8123, draws=250)
    assert result == reporting.paired_intervals(samples, pairs, seed=8123, draws=250)
    for n in [6, 3, 12]:
        I = reporting.circular_indices(80, n, 250, 8123)
        assert I.shape == (250,80)
        for j in range(0,80,n):
            diffs = np.diff(I[:,j:j+n], axis=1) % 80
            assert (diffs == 1).all()
        assert (np.diff(I[:,:n], axis=1) == -79).any()
        x = result["blocks"][str(n)]
        assert x["marginal"]["original"] == x["marginal"]["duplicate"]
        for name, interval in x["paired"][0]["difference"].items():
            assert interval["upper"] == interval["lower"] == 0., name
        interval = x["paired"][1]["difference"]["net_annual_mean"]
        assert [interval["lower"],interval["upper"],interval["estimate"]] == pytest.approx([.06,.06,.06])
        # Independent formula for each resampled net Sharpe, including sample volatility, tests actual interval endpoints.
        net = np.array([r["gross"] - .00189*r["trade"] for r in rows])
        sr = [math.sqrt(12)*statistics.mean(net[ix])/statistics.stdev(net[ix]) for ix in I]
        check = x["marginal"]["original"]["net_sharpe"]
        assert [check["lower"],check["upper"]] == pytest.approx(np.quantile(sr,[.025,.975]))
    with pytest.raises(ValueError, match="complete"):
        reporting.paired_intervals(samples, [("original","unknown")], seed=8123, draws=25)


def test_run_summaries_preserve_failed_and_duplicate_selections():
    summary = reporting.summarize(make_rows())
    example = dict(strategy="spread", method="scalar", checkpoint=64, return_scaling="none", summary=summary, error=None)
    records = [example.copy(), example.copy(), dict(example, return_scaling="historical_volatility", error="FIT_FAILED", summary=None)]
    report = reporting.aggregate(records)
    assert len(report["by_method"]) == 1 and len(report["by_method_and_return_scaling"]) == 2
    a = report["by_method"][0]
    assert a["records"] == 3 and a["failures"] == {"FIT_FAILED":1}
    assert a["financials"]["net_sharpe"] == {"n":2, "mean":summary["net"]["sharpe"],
            "median":summary["net"]["sharpe"], "sample_sd":0}


def test_historical_risk_uses_historical_dates_and_strict_calendar():
    rows = make_rows()[:76]
    for i, row in enumerate(rows):
        row.update(month=reporting.SEARCH_MONTHS[i], gross=-.01 if i == 0 else 0., trade=0.)
    summary = reporting.summarize(rows, period="search")
    assert reporting.SEARCH_MONTHS[-1] == "2013-11" and summary["n_months"] == 76
    assert summary["maximum_additive_drawdown"] == {"depth": .01, "peak_month":"2007-07", "trough_month":"2007-08"}
    with pytest.raises(ValueError, match="January"):
        reporting.summarize(rows)
    with pytest.raises(ValueError, match="August 2007"):
        reporting.summarize(make_rows(), period="search")
