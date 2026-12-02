"""Stage three, proposed wording (not frozen): what the language model is sent in one search, and how its reply is read.

One search = 64 proposal slots for one portfolio strategy. The first request asks for eight configurations; each later request
asks for one and carries the search's own earlier proposals with their scores or error codes, and nothing else.

Rules built in here:
  * the values of a setting that has no natural order are listed in an order drawn from `order_seed` (one seed per search, the
    same order in all its requests), so that no value is systematically first;
  * a reply is read item by item: a missing or invalid item uses its slot and gets INVALID_CONFIGURATION, the other items stand;
  * with one factor the covariance estimate has no effect: any allowed form of it is read as "sample";
  * an invalid proposal is shown in the history with recognised setting names only, and a value that is not listed is shown as null,
    so that no free text of an earlier reply returns to the model;
  * build_request depends on its arguments only, and its text is the same for the same arguments (sorted, fixed formatting).
Nothing here computes a score."""
import json
import random
import re

SLOTS, FIRST_BATCH = 64, 8
MODEL_TEXT = ("Each month the evaluator fits a latent factor model using historical bond returns and characteristics. "
              "A bond's lagged characteristics determine its estimated factor exposures and, when pricing alpha is unrestricted, "
              "can also enter its expected return directly.")
INSTRUCTION = ("Choose configurations for the assigned strategy. Maximize the highest annualized net Sharpe ratio found within "
               f"{SLOTS} proposal slots. Every proposal uses one slot, including a repeated or an invalid one. The same configuration "
               "always returns the same score, or the same error code. Use only the listed settings and values. Return only JSON in the requested form.")
OBJECTIVE = ("The score is the square root of 12 times the mean monthly net excess return divided by the sample standard deviation "
             "of the same monthly net returns. The net return is the gross excess return minus 0.00189 times the absolute dollar "
             "amount traded, summed across bonds. A larger score is better.")
STRATEGY = {
    "spread": "Rank eligible bonds by predicted scaled excess return. Buy high-ranked bonds and short low-ranked bonds.",
    "tangency": ("Combine the factor-replicating bond portfolios using their estimated payoff means and covariance. "
                 "Target 1% predicted monthly volatility before dollar positions are smoothed."),
}
ERRORS = {
    "INVALID_CONFIGURATION": "the proposal was not in the requested form or used a setting or value that is not listed",
    "FIT_FAILED": "the model could not be fitted with these settings",
    "PORTFOLIO_FAILED": "the portfolio could not be formed in at least one month",
    "UNDEFINED_SCORE": "the score could not be computed",
}
# name: (description, {value: meaning}, values have a natural order, strategies)
SETTINGS = {
    "factors": ("Number of latent factors.", {k: "" for k in range(1, 9)}, True, ("spread", "tangency")),
    "return_scaling": ("What bond returns are divided by before the model is fitted.",
                       {"duration_spread": "duration times spread", "historical_volatility": "the bond's historical volatility",
                        "none": "nothing; returns stay in their original units"}, False, ("spread", "tangency")),
    "characteristics": ("How each characteristic is transformed within each month.",
                        {"cross_sectional_rank": "replaced by its rank", "clipped_z_score": "standardized after its 1st and 99th percentile tails are clipped"},
                        False, ("spread", "tangency")),
    "fit_history": ("Months used for each monthly fit. Fitting starts after 36 historical months.",
                    {"expanding": "all earlier months", "rolling_60": "at most the latest 60 earlier months"}, False, ("spread", "tangency")),
    "pricing_alpha": ("Characteristic-based pricing alpha.", {"restricted": "set to zero", "unrestricted": "estimated"}, False, ("spread", "tangency")),
    "factor_mean": ("History used for each factor's mean.",
                    {"full": "all months of the fit", "half_blend": "the equal-weight blend of the two other means", "recent_36": "the latest 36 months of the fit"},
                    True, ("spread", "tangency")),     # ordered by the weight of the recent months: 0, one half, 1
    "smoothing": ("Fraction of the previous dollar holding of an eligible bond that is kept; the rest moves to the new target.",
                  {round(k / 10, 1): "" for k in range(10)}, True, ("spread", "tangency")),
    "entry_fraction": ("Fraction at each end of the monthly ranking that enters its side.",
                       {"one_tenth": "", "one_fifth": "", "one_third": ""}, True, ("spread",)),
    "leg_weights": ("Weights of the selected bonds within their side, in scaled-return units.",
                    {"equal": "the same weight for every bond", "amount_outstanding": "in proportion to the bond's amount outstanding"}, False, ("spread",)),
    "retention_buffer": ("Extra percentile points an existing position may move beyond the entry boundary before it leaves its side.",
                         {0: "", 5: "", 10: ""}, True, ("spread",)),
    "covariance_history": ("History used for the covariance of the factor portfolios.",
                           {"full": "all months of the fit", "recent_36": "the latest 36 months of the fit"}, False, ("tangency",)),
    "covariance_estimator": ("Covariance estimate. With one factor this setting has no effect and may be left out.",
                             {"sample": "the sample covariance", "ledoit_wolf": "Ledoit-Wolf shrinkage toward a scaled identity"}, False, ("tangency",)),
}


def settings_of(strategy):
    return [n for n, s in SETTINGS.items() if strategy in s[3]]


def _listed(name, order_seed):
    values = list(SETTINGS[name][1])
    if not SETTINGS[name][2]:
        random.Random(f"{order_seed}:{name}").shuffle(values)
    return values


def shown_proposal(strategy, raw):
    """What the history shows of a proposal: recognised settings only; a value that is not listed becomes None."""
    if not isinstance(raw, dict):
        return {}
    out = {}
    for n in settings_of(strategy):
        if n in raw:
            v = raw[n]
            allowed = list(SETTINGS[n][1])
            if isinstance(v, bool) or not isinstance(v, (str, int, float)) or isinstance(v, str) != isinstance(allowed[0], str) or v not in allowed:
                out[n] = None
            else:
                out[n] = allowed[allowed.index(v)]
    return out


def build_request(strategy, history, order_seed):
    """The complete content of one request, as text. history: the search's own entries, each {"slot", "proposal", "score"} or
    {"slot", "proposal", "error"}, in slot order. An empty history gives the first request (eight configurations)."""
    if strategy not in STRATEGY:
        raise ValueError("unknown strategy")
    slots_used = [h["slot"] for h in history]
    if slots_used != list(range(1, len(history) + 1)) or (history and len(history) < FIRST_BATCH) or len(history) >= SLOTS:
        raise ValueError("the history must hold slots 1 to n in order, with n = 0 or 8 to 63")
    for h in history:
        if ("score" in h) == ("error" in h) or ("error" in h and h["error"] not in ERRORS) or set(h) - {"slot", "proposal", "score", "error"}:
            raise ValueError("a history entry holds a slot, the proposal, and either a score or a listed error code")
        if "score" in h and not (isinstance(h["score"], str) and re.fullmatch(r"-?[0-9]+[.][0-9]{6}", h["score"])):
            raise ValueError("a score is text with six decimals")
    first = not history
    body = {
        "instructions": INSTRUCTION,
        "model": MODEL_TEXT,
        "strategy": STRATEGY[strategy],
        "objective": OBJECTIVE,
        "settings": [{"name": n, "description": SETTINGS[n][0],
                      "values": [{"value": v, "meaning": SETTINGS[n][1][v]} if SETTINGS[n][1][v] else {"value": v} for v in _listed(n, order_seed)]}
                     for n in settings_of(strategy)],
        "error_codes": ERRORS,
        "request": (f"Submit {FIRST_BATCH} configurations together as one JSON array of objects, before receiving any scores. Each object gives one value for every setting. The first eight entries are read one by one: a missing or invalid entry uses its slot, and entries beyond the eighth are ignored."
                    if first else
                    f"Review this search's earlier proposals and their scores or error codes. Submit one configuration for slot {len(history) + 1} as one JSON object "
                    "that gives one value for every setting."),
        "history": [dict(h, proposal=shown_proposal(strategy, h.get("proposal"))) for h in history],
    }
    return json.dumps(body, ensure_ascii=False, indent=1)


def read_proposal(strategy, obj):
    """(canonical configuration, None) or (None, "INVALID_CONFIGURATION")."""
    bad = (None, "INVALID_CONFIGURATION")
    names = settings_of(strategy)
    if not isinstance(obj, dict) or set(obj) - set(names):
        return bad
    out = {}
    for n in names:
        v = obj.get(n)
        if n == "covariance_estimator" and obj.get("factors") == 1 and not isinstance(obj.get("factors"), bool):
            if v is not None and (not isinstance(v, str) or v not in SETTINGS[n][1]):
                return bad
            out[n] = "sample"
            continue
        if isinstance(v, bool) or v is None:
            return bad
        allowed = SETTINGS[n][1]
        if isinstance(next(iter(allowed)), str):
            if not isinstance(v, str) or v not in allowed:
                return bad
        elif isinstance(v, (int, float)) and any(v == a for a in allowed):
            v = next(a for a in allowed if a == v)
        else:
            return bad
        out[n] = v
    return out, None


def read_first_batch(strategy, text):
    """Eight results, one per slot, each as read_proposal returns it. Items beyond the eighth are ignored."""
    try:
        items = json.loads(text)
    except (ValueError, TypeError):
        items = None
    if not isinstance(items, list):
        items = []
    items = items[:FIRST_BATCH] + [None] * (FIRST_BATCH - len(items[:FIRST_BATCH]))
    return [read_proposal(strategy, x) for x in items]


def read_one(strategy, text):
    try:
        return read_proposal(strategy, json.loads(text))
    except (ValueError, TypeError):
        return None, "INVALID_CONFIGURATION"
