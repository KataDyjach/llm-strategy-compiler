"""Model-visible Stage 3 request for the revised shared-opening searches."""
import json

from llm_pipeline.stage3_search.v46 import runner as protocol

from .rich import rich_request


VERSION = "stage3-financial-prompt/2026-11-28.1"

SPREAD = (
    "Rank eligible bonds by forecast scaled credit excess return. Buy the high-ranked bonds and short the "
    "low-ranked bonds. Before conversion to dollars the long weights sum to +1 and the short weights to -1. "
    "After conversion the spread strategy has no separate target for gross dollar exposure or portfolio volatility."
)
TRADING = (
    "Each bond's monthly credit excess return is its total return minus the return on its duration-matched "
    "Treasury hedge. Divide each scaled bond target by its current positive return divisor to obtain dollars "
    "per dollar of fixed capital. Set initial holdings to those targets and omit the cost of establishing "
    "the first portfolio. For an eligible bond, apply smoothing to its previous dollar holding and move the "
    "remaining fraction to its new dollar target. When its target falls to zero, retain the smoothing fraction "
    "of its previous holding. When a bond leaves the eligible universe, set its entire holding to zero. On "
    "re-entry use a previous holding of zero. Compute gross excess return from dollar holdings and unscaled "
    "credit excess returns. For each month subtract 0.00189 times the sum of absolute changes in dollar "
    "holdings from this month to the next, across all bonds held in either month."
)
DESCRIPTIONS = {
    "return_scaling": "Divisor applied to each bond's credit excess return before fitting the model.",
    "fit_history": "Historical months ending before the forecast month. The first fit requires 36 historical months.",
    "pricing_alpha": "Characteristic-based pricing alpha in each month's model fit.",
    "retention_buffer": (
        "For a bond in last month's long or short target, extend that side's retention boundary by this many "
        "percentile points. A bond held only because of smoothing must meet the entry boundary to rejoin the target. "
        "Determine target membership before smoothing dollar holdings."
    ),
}
MEANINGS = {
    ("return_scaling", "duration_spread"): (
        "Use the larger of 0.25 and 4.25 times lagged spread duration in years times lagged "
        "option-adjusted spread in decimal units."
    ),
    ("return_scaling", "historical_volatility"): (
        "Use the sample standard deviation of the bond's monthly total returns in decimal units over the "
        "preceding 24 calendar months. Require at least 12 observed returns and floor the divisor at 0.01."
    ),
    ("characteristics", "cross_sectional_rank"): (
        "Rank each lagged characteristic across the eligible bonds that month, averaging ranks for ties. "
        "Use (r - 1) / (r_max - 1) - 0.5, where r_max is the largest assigned rank."
    ),
    ("characteristics", "clipped_z_score"): (
        "Within the same monthly cross-section clip each lagged characteristic at its 1st and 99th "
        "percentiles using linear interpolation. Subtract its clipped mean and divide by its clipped "
        "population standard deviation. Set a constant clipped column to zero."
    ),
    ("fit_history", "expanding"): "Use all historical months available to the current fit.",
    ("fit_history", "rolling_60"): "Use up to the latest 60 historical months available to the current fit.",
    ("pricing_alpha", "restricted"): "Set the characteristic-based alpha coefficients to zero.",
    ("pricing_alpha", "unrestricted"): "Estimate the characteristic-based alpha coefficients along with the factor loadings.",
}
FACTOR_MEAN = {
    "spread": "Average the estimated factor returns in the current fit to forecast scaled credit excess returns. "
              "With unrestricted pricing alpha, add the bond's estimated alpha to its factor-based forecast.",
    "tangency": "Average the historical payoffs of the factor-replicating bond portfolios in the current fit. "
                "With unrestricted pricing alpha, these payoffs include the alpha contribution of their holdings.",
}


def build_request(strategy, block, mode, opening, continuation, order_seed, *, lookup_record=None):
    """Reuse the frozen menu order, search-record validation and information boundary for every request."""
    scored = mode in {"scalar", "financial"}
    if not scored and mode not in {"opening", "withheld"}:
        raise ValueError("unknown feedback condition")
    if (mode == "financial" and not callable(lookup_record)) or (mode != "financial" and lookup_record is not None):
        raise ValueError("only financial feedback accepts and requires a record lookup")

    body = json.loads(protocol.build_request(
        strategy, block, "shown" if scored else mode, opening, continuation, order_seed,
    ))
    body["instructions"] = (
        "Choose configurations to maximize the highest annualized net Sharpe achieved within 64 proposal trials. "
        "Each requested configuration consumes one trial, including a repeat or an invalid submission. "
        "The same configuration returns the same score or evaluation error. Return only the requested JSON."
    )
    if strategy == "spread":
        body["strategy"] = SPREAD
    body["trading"] = TRADING
    for setting in body["settings"]:
        name = setting["name"]
        if name == "factor_mean":
            setting["description"] = FACTOR_MEAN[strategy]
        elif name in DESCRIPTIONS:
            setting["description"] = DESCRIPTIONS[name]
        for option in setting["values"]:
            key = (name, option["value"])
            if key in MEANINGS:
                option["meaning"] = MEANINGS[key]
    if mode == "opening":
        width = min(protocol.START - len(body["history"]), protocol.CAP - body["slots_used"])
        noun = "configuration" if width == 1 else "configurations"
        body["request"] = (
            f"Submit exactly {width} {noun} as one JSON array before receiving results for this batch. "
            "Give one listed value for each required setting in each object. Each requested array position "
            "is assessed separately and consumes one trial, including missing or invalid items. Items beyond "
            "the requested length are ignored."
        )
        if opening:
            body["request"] += (
                " The history shows earlier successful proposals marked EVALUATED. Omitted trial numbers "
                "consumed budget. Numerical scores are withheld during opening replacements."
            )
    else:
        body["request"] = (
            f"Review the chronological history and submit one JSON object for trial {body['slots_used'] + 1}. "
            "Give one listed value for each required setting."
        )
        if mode == "withheld":
            body["request"] += " EVALUATED denotes a completed evaluation with its numerical score withheld."
    encoded = json.dumps(body, ensure_ascii=False, allow_nan=False, indent=2).encode("utf-8")
    return rich_request(encoded, lookup_record) if mode == "financial" else encoded
