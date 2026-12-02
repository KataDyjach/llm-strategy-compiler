"""Offline Stage 3 v4.6 prompt contract. Network clients and financial data have no role here."""
import json
from dataclasses import dataclass

from domain import SETTINGS, _listed, read_proposal, settings_of, shown_proposal

CAP = 64
START = 8
ERRORS = {
    "INVALID_CONFIGURATION": "The submission failed the settings or JSON rules.",
    "FIT_FAILED": "The requested model fit failed.",
    "PORTFOLIO_FAILED": "Portfolio construction failed.",
    "UNDEFINED_SCORE": "The evaluation could not produce a finite score.",
}
STRATEGIES = {
    "spread": "Rank eligible bonds by forecast scaled excess return. Buy the high-ranked bonds and short the low-ranked bonds. Allocate each leg in scaled-return units before converting individual targets to dollars.",
    "tangency": "Combine factor-replicating bond portfolios using estimated payoff means and covariance. Target 1% predicted monthly volatility before converting scaled bond targets to dollars and smoothing dollar holdings.",
}
K1 = ("For one-factor tangency, omit covariance_estimator, use null, or supply either listed value. "
      "All map to sample. For two or more factors, supply exactly one listed estimator.")
MEANINGS = {
    ("return_scaling", "duration_spread"): "Divide by the larger of 0.25 and 4.25 times duration in years times decimal spread.",
    ("return_scaling", "historical_volatility"): "Divide by lagged 24-month bond-return volatility in decimal units, floored at 0.01.",
    ("return_scaling", "none"): "Use a divisor of one.",
}
@dataclass(frozen=True)
class Observation:
    strategy: str
    block: str
    owner: str
    slot: int
    proposal: object
    score_millionths: int | None = None
    error: str | None = None


def score_text(units):
    whole, frac = divmod(abs(units), 10**6)
    return f"{'-' if units < 0 else ''}{whole}.{frac:06d}"


def valid_record(record, strategy, block, owner, slot):
    if not isinstance(record, Observation) or (record.strategy, record.block, record.owner) != (strategy, block, owner):
        raise ValueError("incorrect ledger ownership")
    if type(record.slot) is not int or record.slot != slot:
        raise ValueError("noncontiguous or invalid slot")
    proposal, parse_error = read_proposal(strategy, record.proposal)
    if (record.score_millionths is None) == (record.error is None):
        raise ValueError("each slot needs exactly one result")
    if record.error is not None and record.error not in ERRORS:
        raise ValueError("unknown public error")
    if record.score_millionths is not None and type(record.score_millionths) is not int:
        raise ValueError("score must be integer millionths")
    if bool(parse_error) != (record.error == "INVALID_CONFIGURATION"):
        raise ValueError("proposal validity disagrees with recorded outcome")
    return proposal


def build_request(strategy, block, mode, opening, continuation, order_seed):
    """Return deterministic bytes for the model-visible content of one stateless request."""
    if strategy not in STRATEGIES or mode not in {"opening", "shown", "withheld"}:
        raise ValueError("unknown strategy or mode")
    if type(order_seed) is not int or not isinstance(block, str) or not block:
        raise ValueError("invalid run metadata")
    seen, history, finite = {}, [], 0
    used = len(opening) + len(continuation)
    if used >= CAP:
        raise ValueError("proposal budget exhausted")
    # An opening request may be rendered only between complete committed arrays.
    if 0 < len(opening) < START:
        raise ValueError("opening batch incomplete")
    batch_end = START
    for i, record in enumerate((*opening, *continuation), start=1):
        initial = i <= len(opening)
        if initial and finite == START:
            raise ValueError("opening continued beyond eight finite scores")
        owner = "opening" if initial else mode
        config = valid_record(record, strategy, block, owner, i)
        if config is not None:
            key = tuple(config.items())
            outcome = (record.score_millionths, record.error)
            if key in seen and seen[key] != outcome:
                raise ValueError("inconsistent deterministic outcomes")
            seen[key] = outcome
        if initial and record.score_millionths is not None:
            finite += 1
        if initial and i == batch_end and i < len(opening):
            batch_end += min(START - finite, CAP - i)
        # Replacement batches see only successes. After the opening both arms see every public failure.
        if mode != "opening" or record.error is None:
            visible = {"slot": i, "proposal": config if config is not None else shown_proposal(strategy, record.proposal)}
            if record.error:
                visible["error"] = record.error
            elif mode == "shown":
                visible["score"] = score_text(record.score_millionths)
            else:
                visible["status"] = "EVALUATED"
            history.append(visible)
    if opening and len(opening) != batch_end:
        raise ValueError("opening top-up batch incomplete")
    if mode == "opening":
        if continuation or finite == START:
            raise ValueError("opening is complete")
        n = min(START - finite, CAP - used)
        action = (f"Submit exactly {n} configurations as one JSON array before receiving results for this batch. "
                  "Give one listed value for each required setting in each object. "
                  "Each array position is assessed separately. Missing or invalid items use their slots. "
                  "Items beyond the requested length are ignored.")
        if opening:
            action += (" Review your earlier successful proposals. EVALUATED denotes a completed evaluation. "
                       "Unlisted slot numbers consumed budget. Numerical scores are withheld during opening replacements.")
    else:
        if finite != START:
            raise ValueError("eight finite opening observations required")
        action = (f"Review the ordered history and submit one JSON object for slot {used + 1}. "
                  "Give one listed value for each required setting. EVALUATED denotes a completed evaluation with its numerical score withheld.")
    body = {
        "instructions": "Choose configurations to maximize the highest annualized net Sharpe achieved in 64 proposal slots. Every requested position, including a repeat or an invalid item, consumes one slot. The same configuration returns the same score or error. Return only the requested JSON.",
        "model": "Each month the evaluator fits a latent factor model using historical bond returns and characteristics. A bond's lagged characteristics determine its estimated factor exposures and, when pricing alpha is unrestricted, can also enter its expected return directly.",
        "strategy": STRATEGIES[strategy],
        "objective": "Maximize the square root of 12 times the mean monthly net excess return divided by the sample standard deviation of those monthly net returns. Scores are reported to six decimals when disclosed.",
        "trading": ("Divide each scaled bond target by its current positive return divisor to obtain dollars per dollar of fixed capital. "
                    "Set initial holdings to those targets and omit the cost of establishing the first book. "
                    "For each eligible bond, hold the smoothing fraction of its previous dollar holding plus the complementary fraction of its current dollar target. "
                    "An eligible bond with a zero target retains the smoothing fraction of its previous holding. Fully liquidate exits and initialize re-entries from zero. "
                    "Compute gross excess return from the dollar holdings and unscaled excess returns. Subtract 0.00189 times the sum of absolute changes in dollar holdings from this month to next month across the union of both months' bonds."),
        "settings": [
            {"name": name, "description": K1 if name == "covariance_estimator" else SETTINGS[name][0],
             "values": [{"value": v, **({"meaning": meaning} if (meaning := MEANINGS.get((name, v), SETTINGS[name][1][v])) else {})}
                        for v in _listed(name, order_seed)]}
            for name in settings_of(strategy)
        ],
        "error_codes": ERRORS,
        "slots_used": used,
        "request": action,
        "history": history,
    }
    return json.dumps(body, ensure_ascii=False, allow_nan=False, indent=2).encode("utf-8")


def read_reply(strategy, text, *, opening_width=None):
    """Parse a committed array item by item, or one sequential proposal. Excess items do not enter the search record."""
    if strategy not in STRATEGIES or (opening_width is not None and (type(opening_width) is not int or not 1 <= opening_width <= START)):
        raise ValueError("invalid request metadata")
    try:
        obj = json.loads(text)
    except (TypeError, ValueError):
        obj = None
    if opening_width is None:
        return [read_proposal(strategy, obj)]
    items = obj if isinstance(obj, list) else []
    return [read_proposal(strategy, items[i] if i < len(items) else None) for i in range(opening_width)]
