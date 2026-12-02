"""Later-period performance and paired time-series uncertainty on fixed capital (protocol p. 12)."""
from __future__ import annotations

from collections import Counter, defaultdict
import math

import numpy as np

from llm_pipeline.stage3_search.evaluator import config as C


MONTHS = tuple(f"{2014 + i // 12:04d}-{1 + i % 12:02d}" for i in range(80))
SEARCH_MONTHS = tuple(f"{2007 + (i + 7) // 12:04d}-{1 + (i + 7) % 12:02d}" for i in range(76))
BLOCK_LENGTHS = (6, 3, 12)
RETURN_METRICS = ("annual_mean", "annual_volatility", "sharpe")


def _check_months(rows, period="later"):
    if period not in ("search", "later"):
        raise ValueError(f"Unknown reporting period {period!r}")
    months = MONTHS if period == "later" else SEARCH_MONTHS
    if tuple(row["month"] for row in rows) != months:
        label = "January 2014 through August 2020" if period == "later" else "August 2007 through November 2013"
        raise ValueError(f"Expected exactly {label} in chronological order")
    return months


def _column(rows, name, *, nonnegative=False):
    values = np.array([row[name] for row in rows], dtype=float)
    if not np.isfinite(values).all() or (nonnegative and np.any(values < 0)):
        raise ValueError(f"Invalid monthly {name}")
    return values


def _number(value):
    return float(value) if np.isfinite(value) else None


def _stats(returns, denominator=None):
    """Use the evaluator's sample variance and relative zero-dispersion rule, also across draws."""
    x = np.asarray(returns, dtype=float)
    d = x if denominator is None else np.asarray(denominator, dtype=float)
    avg = 12 * x.mean(axis=-1)
    hi, lo = d.max(axis=-1), d.min(axis=-1)
    flat = (hi - lo) <= C.FLAT_RELATIVE_RANGE * np.maximum(np.abs(hi), np.abs(lo))
    vol = np.where(flat, 0.0, math.sqrt(12) * d.std(axis=-1, ddof=1))
    score = np.divide(avg, vol, out=np.full_like(avg, np.nan), where=vol > 0)
    return dict(annual_mean=avg, annual_volatility=vol, sharpe=score)


def _scalar_stats(returns):
    return {k: _number(v) for k, v in _stats(returns).items()}


def _drawdown(net, months, initial_month):
    # Profit and loss begins at zero immediately before the first scored month.
    cumulative = np.r_[0., np.cumsum(net)]
    peaks = np.maximum.accumulate(cumulative)
    declines = peaks - cumulative
    trough = int(np.argmax(declines))
    if declines[trough] == 0:
        return dict(depth=0.0, peak_month=None, trough_month=None)
    # Latest peak preceding the first deepest trough, including the opening boundary.
    peak = int(np.flatnonzero(cumulative[:trough] == peaks[trough])[-1])
    return dict(depth=float(declines[trough]), peak_month=months[peak - 1] if peak else initial_month,
                trough_month=months[trough - 1])


def summarize(rows, *, period="later"):
    """Summarize the full prespecified calendar in decimal fixed-capital units."""
    months = _check_months(rows, period)
    initial_month = "2013-12" if period == "later" else "2007-07"
    gross = _column(rows, "gross")
    trade = _column(rows, "trade", nonnegative=True)
    scaled_trade = _column(rows, "trade_scaled", nonnegative=True)
    exposure = _column(rows, "exposure", nonnegative=True)
    eligible = _column(rows, "n_eligible", nonnegative=True)
    held = _column(rows, "n_held", nonnegative=True)
    if np.any(held > eligible) or np.any(eligible % 1) or np.any(held % 1):
        raise ValueError("Invalid monthly holding counts")
    conc = np.array([np.nan if r["concentration"] is None else r["concentration"] for r in rows], dtype=float)
    positive = exposure > 0
    if (np.any(~np.isfinite(conc[positive])) or np.any(conc[positive] < 0) or
            np.any(conc[positive] > 1 + 1e-12) or np.any(np.isfinite(conc[~positive]))):
        raise ValueError("Concentration must be a finite share for invested months and undefined otherwise")

    net = gross - C.COST_RATE * trade
    scaled_net = gross - C.COST_RATE * scaled_trade
    worst = int(np.argmin(net))
    breaches = np.flatnonzero(net <= -1.)
    coverage_mask = eligible > 0
    sensitivity = {}
    for rate in (0., C.COST_RATE, 2 * C.COST_RATE):
        repriced = gross - rate * trade
        sensitivity[f"{rate * 1e4:g}"] = _scalar_stats(repriced)

    return {
        "n_months": len(rows), "gross": _scalar_stats(gross), "net": _scalar_stats(net),
        "annual_cost_per_dollar": float(12 * C.COST_RATE * trade.mean()),
        "mean_monthly_trade": float(trade.mean()),
        "mean_monthly_turnover": float(np.mean(trade[positive] / exposure[positive])) if positive.any() else None,
        "undefined_turnover_months": int((~positive).sum()),
        "mean_largest_absolute_holding_share": float(conc[positive].mean()) if positive.any() else None,
        "maximum_largest_absolute_holding_share": float(conc[positive].max()) if positive.any() else None,
        "mean_eligible_bonds": float(eligible.mean()), "mean_held_bonds": float(held.mean()),
        "mean_fraction_of_eligible_held": float(np.mean(held[coverage_mask] / eligible[coverage_mask])) if coverage_mask.any() else None,
        "mean_gross_dollar_leverage": float(exposure.mean()), "maximum_gross_dollar_leverage": float(exposure.max()),
        "maximum_additive_drawdown": _drawdown(net, months, initial_month),
        "worst_month": {"month": months[worst], "net_return": float(net[worst]), "gross_dollar_leverage": float(exposure[worst])},
        "breach_count": len(breaches),
        "losses_at_least_one_dollar": [
            dict(month=months[i], net_return=float(net[i]), gross_dollar_leverage=float(exposure[i])) for i in breaches
        ],
        "net_returns_by_one_way_cost_bps": sensitivity,
        "sharpe_by_cost_basis_and_volatility": {
            "dollar_net_sd": _number(_stats(net)["sharpe"]), "dollar_gross_sd": _number(_stats(net, gross)["sharpe"]),
            "scaled_net_sd": _number(_stats(scaled_net)["sharpe"]), "scaled_gross_sd": _number(_stats(scaled_net, gross)["sharpe"]),
        },
    }


def circular_indices(n_months, block_length, draws, seed):
    """One shared sample of month indices per draw; independent starts with circular wraparound."""
    if not 1 <= block_length <= n_months or draws < 1:
        raise ValueError("Invalid bootstrap block length or number of draws")
    rng = np.random.default_rng(np.random.SeedSequence([seed, block_length]))
    block_count = math.ceil(n_months / block_length)
    starts = rng.integers(0, n_months, size=(draws, block_count))
    indices = (starts[:, :, None] + np.arange(block_length)) % n_months
    return indices.reshape(draws, -1)[:, :n_months]


def _interval(values):
    finite = values[np.isfinite(values)]
    bounds = np.quantile(finite, [0.025, 0.975]).tolist() if len(finite) else [None, None]
    return dict(lower=bounds[0], upper=bounds[1], valid_draws=len(finite), undefined_draws=len(values) - len(finite))


def paired_intervals(series_by_id, comparisons, *, seed, draws=10_000):
    """Per-selection percentile intervals and left-minus-right paired differences for all six return metrics.

    All selections and references use identical sampled calendar indices. Undefined statistics are
    counted in each interval. Intervals use finite draws and are conditional on their validity.
    """
    unique, ids = {}, {}
    for name, rows in series_by_id.items():
        _check_months(rows)
        gross = _column(rows, "gross")
        net = gross - C.COST_RATE * _column(rows, "trade", nonnegative=True)
        key = (gross.tobytes(), net.tobytes())
        ids[name] = key
        unique.setdefault(key, (gross, net))
    comparisons = list(comparisons)
    for left, right in comparisons:
        if left not in ids or right not in ids:
            raise ValueError(f"Both sides of paired comparison need complete monthly returns: {left}, {right}")

    observed = {}
    for key, series in unique.items():
        observed[key] = {f"{kind}_{metric}": float(value)
                         for kind, ret in zip(("gross", "net"), series) for metric, value in _stats(ret).items()}
    blocks = {}
    for length in BLOCK_LENGTHS:
        indices = circular_indices(len(MONTHS), length, draws, seed)
        samples, intervals = {}, {}
        for key, series in unique.items():
            metrics = {}
            for kind, ret in zip(("gross", "net"), series):
                metrics.update({f"{kind}_{name}": values for name, values in _stats(ret[indices]).items()})
            samples[key] = metrics
            intervals[key] = {metric: dict(estimate=_number(observed[key][metric]), **_interval(values))
                              for metric, values in metrics.items()}
        pair_cache, paired = {}, []
        for left, right in comparisons:
            pair = (ids[left], ids[right])
            if pair not in pair_cache:
                a, b = samples[pair[0]], samples[pair[1]]
                pair_cache[pair] = {k: dict(estimate=_number(observed[pair[0]][k] - observed[pair[1]][k]),
                                            **_interval(a[k] - b[k])) for k in a}
            paired.append({"left": left, "right": right, "difference": pair_cache[pair]})
        blocks[str(length)] = dict(marginal={name: intervals[key] for name, key in ids.items()}, paired=paired)
    return dict(seed=seed, draws=draws, primary_block_length=6, confidence_level=0.95, blocks=blocks)


def _distribution(values):
    if not values:
        return dict(n=0, mean=None, median=None, sample_sd=None)
    return dict(n=len(values), mean=float(np.mean(values)), median=float(np.median(values)),
                sample_sd=float(np.std(values, ddof=1)) if len(values) > 1 else None)


def aggregate(records):
    """Run-level dispersion and failures per portfolio/method/checkpoint, also stratified by selected return scaling."""
    by_arm = defaultdict(list)
    by_scaling = defaultdict(list)
    for r in records:
        key = (r["strategy"], r["method"], r["checkpoint"])
        by_arm[key].append(r)
        by_scaling[key + (r["return_scaling"],)].append(r)

    def summarize_groups(groups, columns):
        result = []
        for key, group in groups.items():
            result_row = dict(zip(columns, key))
            result_row["records"] = len(group)
            result_row["failures"] = dict(Counter(r["error"] for r in group if r["error"] is not None))
            result_row["financials"] = {}
            for kind in ("gross", "net"):
                for metric in RETURN_METRICS:
                    # Statistics conditional on finite observations. A zero-variance series still has a defined mean.
                    values = [r["summary"][kind][metric] for r in group if r["summary"] is not None
                              and r["summary"][kind][metric] is not None]
                    result_row["financials"][f"{kind}_{metric}"] = _distribution(values)
            risk_fields = ("mean_gross_dollar_leverage", "maximum_gross_dollar_leverage", "breach_count",
                           "mean_monthly_turnover", "mean_largest_absolute_holding_share", "mean_fraction_of_eligible_held")
            summaries = [r["summary"] for r in group if r["summary"] is not None]
            result_row["risk"] = {field: _distribution([s[field] for s in summaries if s[field] is not None])
                                  for field in risk_fields}
            result_row["risk"]["maximum_additive_drawdown"] = _distribution(
                [s["maximum_additive_drawdown"]["depth"] for s in summaries])
            result_row["risk"]["worst_monthly_net_return"] = _distribution(
                [s["worst_month"]["net_return"] for s in summaries])
            result.append(result_row)
        return result

    labels = ("strategy", "method", "checkpoint")
    return dict(by_method=summarize_groups(by_arm, labels),
                by_method_and_return_scaling=summarize_groups(by_scaling, labels + ("return_scaling",)))
