"""Candidate optimizer menu and parser, adapted from the November 23 request component."""
import random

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


