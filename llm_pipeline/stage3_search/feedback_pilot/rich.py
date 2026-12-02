"""Construct the expanded financial feedback for an already validated, scored v4.6 request."""
import json
import math
from collections.abc import Callable
from decimal import Decimal

import numpy as np

from llm_pipeline.stage3_search.evaluator import config, portfolio


REPORT_DEFINITION = (
    "The score is annualized net Sharpe. Each successful evaluation also shows three diagnostics "
    "over the same search months, in decimal units (0.01 means 1%). "
    "Annualized gross mean excess return is 12 times the arithmetic mean monthly excess return before costs. "
    "Annualized trading cost per dollar of fixed capital is 12 times the mean monthly cost per dollar of fixed capital. "
    "Annualized net volatility is the sample standard deviation of monthly net excess returns times the square root of 12. "
    "The sole selection objective is the highest net Sharpe."
)


def financial_report(record: dict) -> dict[str, str]:
    """Use only the 76 scored months and expose only the three agreed diagnostics."""
    if record["error"] is not None or type(record["score_millionths"]) is not int:
        raise ValueError("financial reports require a successful scored trial")
    private = record["private"]
    calendar = config.SEARCH
    start = private["scored_from"]
    count = private["scored_months"]
    first_book = np.datetime64(calendar.first_month, "M") + np.timedelta64(calendar.first_book, "M")
    if (str(first_book) != private["first_month"] or start != calendar.warmup or count != calendar.scored):
        raise ValueError("the financial report requires the search-period calendar")
    series = private["series"]
    end = start + count
    if len(series["gross"]) != end or len(series["trade"]) != end:
        raise ValueError("the saved monthly series has an unexpected length")
    gross = np.asarray(series["gross"][start:end], dtype=float)
    trade = np.asarray(series["trade"][start:end], dtype=float)
    if gross.shape != (count,) or trade.shape != (count,) or not np.isfinite(trade).all() or (trade < 0).any():
        raise ValueError("invalid monthly series for the financial report")
    costs = config.COST_RATE * trade
    net = gross - costs
    if portfolio.millionths(portfolio.sharpe(net)) != record["score_millionths"]:
        raise ValueError("the monthly report does not reproduce the public score")
    fields = {
        "annualized_gross_mean_excess_return": 12 * float(np.mean(gross)),
        "annualized_trading_cost_per_dollar_of_fixed_capital": 12 * float(np.mean(costs)),
        "annualized_net_volatility": math.sqrt(12) * float(np.std(net, ddof=1)),
    }
    return {key: format(Decimal(repr(value)), ".6f") for key, value in fields.items()}


def rich_request(scalar_request: bytes, lookup_record: Callable[[dict], dict]) -> bytes:
    """Augment only the scored rows in this continuation's outgoing chronological history."""
    body = json.loads(scalar_request)
    history = body["history"]
    if not any("score" in row for row in history) or any("status" in row for row in history):
        raise ValueError("expanded reports require a scored continuation request")
    for row in history:
        if "score" not in row:
            continue
        record = lookup_record(row["proposal"])
        if record["config"] != row["proposal"] or Decimal(row["score"]) * 10**6 != record["score_millionths"]:
            raise ValueError("the financial row does not match the trial configuration and score")
        row["financial_report"] = financial_report(record)
    body["feedback_fields"] = REPORT_DEFINITION
    return json.dumps(body, ensure_ascii=False, allow_nan=False, indent=2).encode("utf-8")
