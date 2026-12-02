"""Portfolio targets, dollar holdings, trading costs and the score (protocol pages 3 to 7).

Units. A scaled target w is a weight on the scaled bond; the dollar target is w / divisor per dollar of fixed capital
(page 4). Holdings are dollar positions. Gross excess return of month t = sum of holdings x raw excess returns. The trade
from the book of t to the book of t + 1 is the sum of absolute changes of the dollar positions over both books (absent = 0)
and is charged, at 0.00189 per dollar, to month t (page 7)."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from decimal import Decimal, ROUND_HALF_EVEN

import numpy as np

from . import config as C


class PortfolioFailed(Exception):
    """A deterministic failure of portfolio construction in a required month."""


class UndefinedScore(Exception):
    """The score formula has no finite value."""


# ----------------------------------------------------------------------------- small numerical rules

def reference_percentile(x: np.ndarray, p: float) -> float:
    """The reference percentile convention (reference_pipeline/utils.py matlab_prctile): sorted value i sits at percentile
    100 (i - 0.5) / n, linear interpolation between, the minimum below the first point and the maximum above the last."""
    v = np.sort(np.asarray(x, dtype=float))
    n = len(v)
    if n == 0:
        return float("nan")
    if n == 1:
        return float(v[0])
    pos = 100.0 * (np.arange(1, n + 1) - 0.5) / n
    if p <= pos[0]:
        return float(v[0])
    if p >= pos[-1]:
        return float(v[-1])
    return float(np.interp(p, pos, v))


def no_dispersion(x) -> bool:
    """True when the series is flat: largest minus smallest is at most FLAT_RELATIVE_RANGE (1e-12) times the largest
    absolute value (decision Z1: B). The computed standard deviation of such a series (76 copies of 0.1, or values equal up
    to the order in which a sum was taken) is numerical noise and must not be read as risk. The test is relative to the
    series' own size, so small values that vary by more than one part in 10^12 of their size keep their dispersion."""
    x = np.asarray(x, dtype=float)
    hi, lo = float(np.max(x)), float(np.min(x))
    return (hi - lo) <= C.FLAT_RELATIVE_RANGE * max(abs(hi), abs(lo))


def selected_mean(history: np.ndarray, choice: str) -> np.ndarray:
    """Page 3. history is (K, months of the current fit). full: all months; recent_36: the latest 36; half_blend: the
    equal-weight average of those two means, factor by factor."""
    w = C.MEAN_RECENT_WEIGHT[choice]
    full = history.mean(axis=1)
    if w == 0.0:
        return full
    recent = history[:, -C.RECENT_MONTHS:].mean(axis=1)
    return recent if w == 1.0 else (1.0 - w) * full + w * recent


def sample_covariance(history: np.ndarray) -> np.ndarray:
    """Page 5: centred on the window's own mean; divisor T - 1 with several factors and T with one (the reference)."""
    K, T = history.shape
    flat = np.array([no_dispersion(row) for row in history])   # a payoff history that does not vary has variance exactly zero
    if K == 1:
        return np.array([[0.0 if flat[0] else float(np.var(history))]])
    if not flat.any():
        return np.atleast_2d(np.cov(history))
    Xc = history - history.mean(axis=1, keepdims=True)
    Xc[flat] = 0.0
    return Xc @ Xc.T / (T - 1)


def ledoit_wolf_covariance(history: np.ndarray):
    """The project's Ledoit-Wolf rule (reference_pipeline/utils.py ledoit_wolf_covariance): the covariance with divisor T,
    shrunk towards the average variance times the identity. Returns (matrix, shrinkage intensity)."""
    X = np.asarray(history, dtype=float)
    K, T = X.shape
    Xc = X - X.mean(axis=1, keepdims=True)
    for k in range(K):
        if no_dispersion(X[k]):
            Xc[k] = 0.0                                        # as in sample_covariance: no variation, variance exactly zero
    S = Xc @ Xc.T / T
    target = (np.trace(S) / K) * np.eye(K)
    d2 = float(np.sum((S - target) ** 2)) / K
    b2bar = 0.0
    for t in range(T):
        x = Xc[:, t:t + 1]
        b2bar += float(np.sum((x @ x.T - S) ** 2))
    b2bar = b2bar / (T ** 2) / K
    delta = 0.0 if d2 <= 0 else min(b2bar, d2) / d2
    return delta * target + (1.0 - delta) * S, float(delta)


def tangency_factor_weights(m: np.ndarray, S: np.ndarray):
    """Page 5: solve S v = m (pseudoinverse if the matrix is singular), scale v by 0.01 / sqrt(v'Sv).
    Returns (v, diagnostics). Raises PortfolioFailed when the predicted variance is not positive or the result not finite."""
    S = np.atleast_2d(np.asarray(S, dtype=float)); m = np.asarray(m, dtype=float)
    fallback = False
    try:
        v = np.linalg.solve(S, m)
    except np.linalg.LinAlgError:
        try:
            pinv = np.linalg.pinv(S)
        except np.linalg.LinAlgError as e:
            raise PortfolioFailed(f"tangency: the covariance matrix has no pseudoinverse: {e}") from e
        v = pinv @ m
        fallback = True
        # In exact arithmetic a mean with no component in the range of S has zero predicted variance. Rounding leaves a
        # tiny positive number instead, so that case is recognised here (fallback only) and marked invalid.
        if np.linalg.norm(S @ v) <= C.PINV_RANGE_TOL * np.linalg.norm(m):
            raise PortfolioFailed("tangency: singular covariance and no predicted variance")
    var = float(v @ S @ v)
    if not (np.isfinite(v).all() and np.isfinite(var)) or var <= 0.0:
        raise PortfolioFailed("tangency: predicted variance is not positive or the weights are not finite")
    v = v * (C.TARGET_VOL / math.sqrt(var))
    if not np.isfinite(v).all():
        raise PortfolioFailed("tangency: scaled weights are not finite")
    with np.errstate(all="ignore"):
        cond = float(np.linalg.cond(S))
    return v, {"pinv": fallback, "cond": cond, "weight_sum": float(v.sum())}


def factor_bond_map(B: np.ndarray):
    """A' for one month: bonds x K matrix whose column k holds the bond weights of factor portfolio k, B (B'B)^-1
    (reference _oos_predict W_f, transposed; pseudoinverse if B'B is singular). Returns (matrix, used pseudoinverse)."""
    BtB = B.T @ B
    try:
        return np.linalg.solve(BtB, B.T).T, False
    except np.linalg.LinAlgError:
        try:
            return (np.linalg.pinv(BtB) @ B.T).T, True
        except np.linalg.LinAlgError as e:
            raise PortfolioFailed(f"tangency: the factor exposures have no pseudoinverse: {e}") from e


# ----------------------------------------------------------------------------- targets

@dataclass
class MonthTarget:
    t: int
    bond: np.ndarray             # positions in panel.bonds of this month's eligible bonds
    scaled: np.ndarray           # scaled target weight per eligible bond (0 for a bond with no target)
    dollar: np.ndarray           # scaled / divisor
    divisor: np.ndarray
    log: dict = field(default_factory=dict)


def spread_scaled_targets(signal, amount, prev_long, prev_short, entry: str, leg_weights: str, buffer_points: int):
    """Pages 3 and 4 for one month. signal: forecast scaled excess return per eligible bond. prev_long / prev_short: boolean,
    the bond was in last month's long / short target. Returns (scaled weights, long mask, short mask, log)."""
    q = C.ENTRY[entry]
    b = float(buffer_points)
    s = np.asarray(signal, dtype=float)
    if not np.isfinite(s).all():
        raise PortfolioFailed("spread: a forecast is not finite")
    lo, hi = reference_percentile(s, q), reference_percentile(s, 100.0 - q)
    long_entry, short_entry = s >= hi, s <= lo
    if b > 0:
        long_keep = prev_long & (s >= reference_percentile(s, 100.0 - q - b))
        short_keep = prev_short & (s <= reference_percentile(s, q + b))
    else:
        long_keep = short_keep = np.zeros(len(s), dtype=bool)
    long_c, short_c = long_entry | long_keep, short_entry | short_keep
    both = long_c & short_c
    long_m, short_m = long_c & ~both, short_c & ~both
    log = {"n_long": int(long_m.sum()), "n_short": int(short_m.sum()), "both_sides": int(both.sum()),
           "kept_long": int((long_m & ~long_entry).sum()), "kept_short": int((short_m & ~short_entry).sum())}
    if not long_m.any() or not short_m.any():
        raise PortfolioFailed("spread: a side of the portfolio is empty")
    w = np.zeros(len(s))
    for mask, sign, name in ((long_m, 1.0, "long"), (short_m, -1.0, "short")):
        if leg_weights == "equal":
            w[mask] = sign / mask.sum()
        elif leg_weights == "amount_outstanding":
            a = np.where(np.isfinite(amount) & (amount > 0), amount, 0.0)[mask]
            if a.sum() > 0:
                w[mask] = sign * a / a.sum()
            else:
                w[mask] = sign / mask.sum()
                log[f"equal_weight_fallback_{name}"] = True
        else:
            raise ValueError(f"unknown leg weights {leg_weights!r}")
    return w, long_m, short_m, log


def spread_targets(panel, fits: dict, path, calendar, factor_mean: str, entry: str, leg_weights: str, buffer_points: int):
    """Scaled and dollar targets of the spread strategy for every book month. Retention uses last month's TARGET membership
    (page 4); a bond absent from last month's eligible universe has none."""
    Z = panel.instruments(path.characteristics)
    den = panel.divisor(path.return_scaling)
    K = path.factors
    nb = len(panel.bonds)
    prev_long = np.zeros(nb, dtype=bool); prev_short = np.zeros(nb, dtype=bool)
    out = []
    for t in range(calendar.first_book, calendar.last_book + 1):
        f = fits[t]
        rows = panel.rows(t)
        z, ids = Z[rows], panel.bond[rows]
        signal = (z @ f.gamma[:, :K]) @ selected_mean(f.factors, factor_mean)
        if path.alpha:
            signal = signal + z @ f.gamma[:, K]                 # page 4: the characteristic-based alpha enters the forecast
        try:
            w, lm, sm, log = spread_scaled_targets(signal, panel.amount[rows], prev_long[ids], prev_short[ids],
                                                   entry, leg_weights, buffer_points)
        except PortfolioFailed as e:
            raise PortfolioFailed(f"{panel.months[t]}: {e}") from e
        prev_long = np.zeros(nb, dtype=bool); prev_short = np.zeros(nb, dtype=bool)
        prev_long[ids[lm]] = True; prev_short[ids[sm]] = True
        out.append(MonthTarget(t, ids, w, w / den[rows], den[rows], log))
    return out


def tangency_targets(panel, fits: dict, path, calendar, factor_mean: str, covariance_history: str, covariance_estimator: str):
    """Scaled and dollar targets of the tangency strategy for every book month (page 5)."""
    Z = panel.instruments(path.characteristics)
    den = panel.divisor(path.return_scaling)
    K = path.factors
    out = []
    for t in range(calendar.first_book, calendar.last_book + 1):
        f = fits[t]
        p = f.payoffs
        m = selected_mean(p, factor_mean)
        window = p if covariance_history == "full" else p[:, -C.RECENT_MONTHS:]
        log = {}
        if covariance_estimator == "sample":
            S = sample_covariance(window)
        elif covariance_estimator == "ledoit_wolf":
            S, log["lw_delta"] = ledoit_wolf_covariance(window)
        else:
            raise ValueError(f"unknown covariance estimator {covariance_estimator!r}")
        try:
            v, d = tangency_factor_weights(m, S)
        except PortfolioFailed as e:
            raise PortfolioFailed(f"{panel.months[t]}: {e}") from e
        log.update(d)
        rows = panel.rows(t)
        A_t, used_pinv = factor_bond_map(Z[rows] @ f.gamma[:, :K])
        log["bond_map_pinv"] = used_pinv
        w = A_t @ v
        if not np.isfinite(w).all():
            raise PortfolioFailed(f"{panel.months[t]}: tangency bond targets are not finite")
        out.append(MonthTarget(t, panel.bond[rows], w, w / den[rows], den[rows], log))
    return out


# ----------------------------------------------------------------------------- holdings, trades, returns

@dataclass
class Account:
    """Monthly series for book months first_book .. last_book - 1 (the months that have a following book)."""
    t: np.ndarray                # month positions
    gross: np.ndarray            # holdings x raw excess returns
    trade: np.ndarray            # sum |dollar holding(t+1) - dollar holding(t)| over both books
    exposure: np.ndarray         # gross dollar holdings at t (sum of absolute positions)
    trade_scaled: np.ndarray     # the same trade measured on the equivalent scaled weights (holding x that date's divisor)
    net: np.ndarray              # gross - 0.00189 x trade
    net_scaled_cost: np.ndarray  # gross - 0.00189 x trade_scaled (cost-basis sensitivity, page 7; private)

    @property
    def cost(self) -> np.ndarray:
        return self.gross - self.net

    @property
    def turnover(self) -> np.ndarray:
        """Page 7: the trade from t to t+1 divided by gross dollar holdings at t; NaN (undefined) where those holdings are zero."""
        out = np.full(len(self.trade), np.nan)
        ok = self.exposure > 0
        out[ok] = self.trade[ok] / self.exposure[ok]
        return out


def account(panel, targets: list, smoothing: float, n_bonds: int | None = None, cost_rate: float = C.COST_RATE,
            keep_holdings: bool = False, order: str = "dollar_first"):
    """Page 4 "How quickly to trade" and page 7. The first holding is its target. Afterwards, for a bond eligible this month,
    holding = smoothing x previous dollar holding + (1 - smoothing) x dollar target; a bond outside this month's eligible
    universe is held at zero (sold in full), so a returning bond starts from zero. No drift adjustment, no renormalisation.
    order="scaled_first" is the local sensitivity of page 4 (smooth the scaled holding, convert at each date); private."""
    g = float(smoothing)
    nb = n_bonds or len(panel.bonds)
    prev = np.zeros(nb); prev_scaled = np.zeros(nb)
    T = len(targets)
    gross = np.full(T - 1, np.nan); trade = np.full(T - 1, np.nan); expo = np.full(T - 1, np.nan); trade_s = np.full(T - 1, np.nan)
    holdings = []
    for i, mt in enumerate(targets):
        cur = np.zeros(nb); cur_scaled = np.zeros(nb)
        if order == "dollar_first":
            cur[mt.bond] = mt.dollar if i == 0 else g * prev[mt.bond] + (1.0 - g) * mt.dollar
            cur_scaled[mt.bond] = cur[mt.bond] * mt.divisor
        elif order == "scaled_first":
            cur_scaled[mt.bond] = mt.scaled if i == 0 else g * prev_scaled[mt.bond] + (1.0 - g) * mt.scaled
            cur[mt.bond] = cur_scaled[mt.bond] / mt.divisor
        else:
            raise ValueError(order)
        if i:
            trade[i - 1] = np.abs(cur - prev).sum()
            trade_s[i - 1] = np.abs(cur_scaled - prev_scaled).sum()
        if i < T - 1:
            r = panel.r_exc[panel.rows(mt.t)]
            gross[i] = float(cur[mt.bond] @ r)
            expo[i] = np.abs(cur).sum()
        if keep_holdings:
            holdings.append((mt.t, mt.bond.copy(), cur[mt.bond].copy()))
        prev, prev_scaled = cur, cur_scaled
    t = np.array([mt.t for mt in targets[:-1]])
    acc = Account(t, gross, trade, expo, trade_s, gross - cost_rate * trade, gross - cost_rate * trade_s)
    return (acc, holdings) if keep_holdings else acc


def sharpe(x: np.ndarray, denominator: np.ndarray | None = None) -> float:
    """sqrt(12) x mean(x) / sample standard deviation (divisor T - 1) of x, or of `denominator` when given (page 7)."""
    x = np.asarray(x, dtype=float)
    d = x if denominator is None else np.asarray(denominator, dtype=float)
    if len(x) < 2 or not (np.isfinite(x).all() and np.isfinite(d).all()):
        raise UndefinedScore("a monthly return is missing or not finite")
    if no_dispersion(d):
        raise UndefinedScore("the monthly returns in the denominator do not vary: the standard deviation is zero")
    sd = float(np.std(d, ddof=1))
    if not np.isfinite(sd) or sd <= 0.0:
        raise UndefinedScore("the standard deviation of the monthly returns is zero or not finite")
    s = math.sqrt(12.0) * float(np.mean(x)) / sd
    if not math.isfinite(s):
        raise UndefinedScore("the score is not finite")
    return s


def scored(acc: Account, calendar) -> np.ndarray:
    """Positions in the account's series of the scored months."""
    sel = (acc.t >= calendar.first_scored) & (acc.t <= calendar.last_scored)
    if sel.sum() != calendar.scored:
        raise ValueError(f"{int(sel.sum())} scored months found, {calendar.scored} required")
    return sel


def millionths(score: float) -> int:
    """Page 9: round once, decimal round-half-to-even, starting from the shortest round-trip decimal representation."""
    if not math.isfinite(score):
        raise UndefinedScore("the score is not finite")
    return int(Decimal(repr(float(score))).quantize(Decimal("0.000001"), rounding=ROUND_HALF_EVEN).scaleb(6).to_integral_value())
