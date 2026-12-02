"""
Utility functions for the reference pipeline.

Rank standardisation, DtS scaling in KPP's units, Sharpe ratio, turnover and
costs, weight smoothing, tangency weights and the Ledoit-Wolf covariance. Every
function works on numpy arrays or pandas Series and none depends on the IPCA
estimator, so each is tested on its own (tests/test_reference_utils.py).
"""

import numpy as np
import pandas as pd


def cross_sectional_rank_scale(x: pd.Series) -> pd.Series:
    """
    Map a cross-section of values to [-0.5, 0.5] via rank, as KPP's code does:

        (tiedrank - 1) / (max(tiedrank) - 1) - 0.5

    data/CorpBond_JF_public-1/JF2_zeroedout_aqrdata.m lines 252 to 254 (and JF2_pubdata.m
    lines 215 to 217): ties get their average rank, the lowest value maps to -0.5 and the
    highest to +0.5 (the paper's "[-0.5, 0.5] interval", KPP p.1979). Verified on Kelly and
    Pruitt's posted files: this formula applied to JF2_pubdata_CHARSforsummary.mat reproduces
    the ranked CHARS of JF2_pubdata.mat exactly on all 5,974 characteristic-months
    (tools/check_rank_formula_2026_10_07.py).

    Decision X (ruling of 7 Oct 2026, "X: align"). Until then this function returned
    rank / (n + 1) - 0.5, a convention taken over from the stage-one schema in July and never
    checked against KPP's code (error register 168).

    NaN entries stay NaN. A month with a single value gives 0 / 0 = NaN, as in MATLAB.
    Intended to be called via df.groupby("date")[col].transform(...).
    """
    r = x.rank(method="average", na_option="keep")
    mx = r.max()
    if not np.isfinite(mx):
        return x
    with np.errstate(invalid="ignore", divide="ignore"):
        return (r - 1.0) / (mx - 1.0) - 0.5


def rank_scale_within_month(x: pd.Series, dates: pd.Series,
                            lo: float | None = None,
                            hi: float | None = None) -> pd.Series:
    """
    The same standardisation as cross_sectional_rank_scale, KPP's
    (tiedrank - 1) / (max - 1) - 0.5 within each month, for a whole column at once (vectorised; no Python call
    per month).

    Used by the diagnostic switch --rank-all-available (decided 5 Oct 2026,
    "H: yes"): KPP's paper build ranks each characteristic over every bond that
    has it in that month, BEFORE the complete-case rule
    (data/CorpBond_JF_public-1/JF2_zeroedout_aqrdata.m: the loop at line 234 meant to
    blank incomplete rows runs once, for the last column only, and the rank
    standardisation at lines 251 to 254 comes after it).

    lo and hi are optional screens: a value below lo or above hi is set to
    missing BEFORE ranking, so it neither receives a rank nor moves the ranks
    of the other bonds. KPP's code does this for DURATION and OAS only
    (lines 174 to 182). Missing values stay missing. The ranks are over the
    non-missing values in the month after the filters.
    """
    v = pd.to_numeric(x, errors="coerce").astype(float)
    if lo is not None:
        v = v.mask(v < lo)
    if hi is not None:
        v = v.mask(v > hi)
    g = v.groupby(pd.Series(np.asarray(dates), index=v.index))
    r = g.rank(method="average", na_option="keep")
    mx = r.groupby(pd.Series(np.asarray(dates), index=v.index)).transform("max")
    # KPP's formula, as cross_sectional_rank_scale (decision X, 7 Oct 2026); 0 / 0 gives NaN
    return ((r - 1.0) / (mx - 1.0).replace(0.0, np.nan)) - 0.5


# KPP's DtS is in the units of their data, not in decimals. Their code,
# data/CorpBond_JF_public-1/JF2_zeroedout_aqrdata.m lines 184-185 (and
# JF2_pubdata.m lines 147-148, with the comment "% ann. vol adjustment"):
#     DTS = squeeze(CHARS(:,loc1,:)).*squeeze(CHARS(:,loc2,:));
#     DTS = DTS ./ 1000 ./ (1/0.425);
# where loc1 is DURATION in years and loc2 is OAS in basis points
# (JF2_pubdata.m line 141 converts their percent spread "to basis as in aqr
# data"). The floor 0.25 is applied to that DTS (JF2_scaling_choices.m line 30).
# Our spread cs is a decimal, so OAS in basis points is 10,000 x cs and
#     KPP's DtS = duration x 10,000 x cs / 1,000 x 0.425 = 4.25 x duration x cs.
DTS_KPP_FACTOR = 4.25


def dts_kpp_units(dur, cs):
    """
    KPP's DtS from a duration in years and a DECIMAL spread: 4.25 x dur x cs
    (see DTS_KPP_FACTOR above).

    Example: duration 5 years, spread 150 bp (cs = 0.015) gives
    5 x 0.015 x 4.25 = 0.31875; KPP's code gives 5 x 150 / 1000 x 0.425,
    the same number.
    """
    return (np.asarray(dur, dtype=float) * np.asarray(cs, dtype=float)
            * DTS_KPP_FACTOR)


def dts_scaled_return(
    ret_vw: np.ndarray,
    hedge_ret: np.ndarray,
    md_dur: np.ndarray,
    cs: np.ndarray,
    floor: float = 0.25,
) -> np.ndarray:
    """
    DtS-scaled credit excess return, KPP equation (10), p.1978.

        r_{i,t+1} = (ret_vw_{i,t+1} - hedge_{i,t+1}) / max(DtS_{i,t}, 0.25)
        DtS_{i,t} = 4.25 x dur_{i,t} x cs_{i,t}      (KPP's units, dts_kpp_units)

    `floor` is KPP's DtS-bar, 0.25, in KPP's units (JF2_scaling_choices.m
    line 30). KPP footnote 15 (p.1978) describe DtS in their data as mean
    0.529, median 0.35, minimum 0.003, maximum 8.9, and the floor as binding
    for about 40 percent.

    Units: an earlier version divided by max(dur x cs, 0.25) with cs in
    decimals. That is KPP's DtS divided by 4.25, with the floor at 1.0625 in
    KPP's units; it bound for 81.5 percent of the fast-run sample, against
    33.2 percent in KPP's units (data/_build/kpp_dts_check_2026-10-05.log).

    hedge_ret is the DURATION-MATCHED Treasury return (OSBAP column tret),
    per KPP's definition of the credit excess return: "bond total return in
    excess of a duration-matched interest rate hedge".

    cs can be negative in the OSBAP panel, making raw DtS negative. The max
    floors those observations at 0.25 rather than flipping the sign of the
    return; KPP's 50 to 2,000 bp spread screen, applied upstream in the
    pipeline, removes them from the universe in any case.

    Parameters
    ----------
    ret_vw    : 1-D array, value-weighted total return for bond i at t+1.
    hedge_ret : 1-D array, duration-matched Treasury return (tret) at t+1.
    md_dur    : 1-D array, duration in years for bond i at t (the pipeline
                passes the spread duration, spread_dur).
    cs        : 1-D array, spread in decimals for bond i at t (the pipeline
                passes the option-adjusted spread, oas).

    Returns
    -------
    1-D array of DtS-scaled credit excess returns.
    """
    excess = ret_vw - hedge_ret
    dts = np.maximum(dts_kpp_units(md_dur, cs), floor)
    return excess / dts


# GROSS SHARPE RATIO DIVISOR (ruling of 24 Oct 2026 15:01: KPP's MATLAB code is followed exactly).
# data/CorpBond_JF_public-1/sharpe.m line 31: "Denom = nanstd(Asset, 1);", the standard deviation with divisor N
# (ddof 0), called by JF2_report_results.m lines 22 to 23 and JF2_report_results_grossptf.m lines 4 to 5.
# sharpe.m lines 32 to 33: a series whose maximum equals its minimum has no ratio (NaN).
# 0 is the code's divisor (the default since 24 Oct 2026); 1 (divisor N - 1) was the rule before that date and is
# restored by reference_pipeline/pipeline.py --sharpe-ddof1, which sets this module value.
SHARPE_DDOF = 0


def annualised_sharpe(monthly_returns: np.ndarray, ddof: int | None = None) -> float:
    """
    Annualised Sharpe ratio from a series of monthly returns, as KPP's sharpe.m computes it.

        Sharpe = (mean / std) * sqrt(12)

    The standard deviation divides by N (ddof 0), sharpe.m line 31 (nanstd(Asset, 1)); ruling of 24 Oct 2026 15:01.
    ddof=None takes the module value SHARPE_DDOF (0; 1 restores the rule before 24 Oct 2026).
    NaN values are dropped before computation (nanstd, nanmean). Returns NaN with fewer than two non-null
    observations, and NaN when every value is the same (sharpe.m lines 32 to 33).

    Parameters
    ----------
    monthly_returns : array-like of monthly portfolio returns.
    ddof            : standard deviation divisor offset, or None for SHARPE_DDOF.

    Returns
    -------
    float -- annualised Sharpe ratio.
    """
    d = SHARPE_DDOF if ddof is None else int(ddof)
    r = np.asarray(monthly_returns, dtype=float)
    r = r[~np.isnan(r)]
    if len(r) < 2 or r.max() == r.min():
        return np.nan
    return float(r.mean() / r.std(ddof=d) * np.sqrt(12))


def annualised_net_sharpe(net_returns: np.ndarray,
                          gross_returns: np.ndarray) -> float:
    """
    KPP's net Sharpe ratio: the mean of the NET monthly return divided by the
    standard deviation of the GROSS monthly return, times sqrt(12).

    Decided 6 Oct 2026 ("O: align"). KPP's code,
    data/CorpBond_JF_public-1/JF2_turnover_calcs.m lines 43 to 48:
        sqrt(12)*( mean(Portfolio - absdeltaw*tcost)/std(Portfolio) )
    where Portfolio is the gross return and absdeltaw*tcost the cost. The
    earlier version divided by the standard deviation of the net return.

    The two arrays are paired month by month and must have the same length;
    a month missing in either is dropped from both. ddof=1, as MATLAB's std.
    Returns NaN with fewer than two usable months.

    Checked again 24 Oct 2026 (ruling of 24 Oct 2026 15:01, follow the MATLAB code exactly):
    JF2_turnover_calcs.m line 44 divides by std(Tangency_Portfolio(loc)) and line 47 by
    std(Spread_Portfolio(loc)); MATLAB's std has divisor N - 1, so this denominator (ddof 1) is
    the code's and is NOT the gross Sharpe ratio's (sharpe.m line 31, ddof 0). The months are the
    code's net months (kpp_forward_costs): the gross series passed here must be the same months.
    """
    n = np.asarray(net_returns, dtype=float)
    g = np.asarray(gross_returns, dtype=float)
    if n.shape != g.shape:
        raise ValueError("annualised_net_sharpe: net and gross series differ in length")
    keep = ~(np.isnan(n) | np.isnan(g))
    n, g = n[keep], g[keep]
    if len(n) < 2:
        return np.nan
    sd = g.std(ddof=1)
    if not np.isfinite(sd) or sd <= 0:
        return np.nan
    return float(n.mean() / sd * np.sqrt(12))


def matlab_prctile(x: np.ndarray, p: float) -> float:
    """
    MATLAB's prctile(x, p) for a vector x and a scalar p in [0, 100].

    MATLAB sorts x (NaN removed), assigns the sorted value x_(i) the percentile
    100 (i - 0.5) / n, interpolates linearly between those points, and returns
    the minimum below the first point and the maximum above the last one.
    numpy's default method is 'linear' with positions (i - 1) / (n - 1), which
    is a different number; numpy's 'hazen' method is the same as MATLAB's.
    Implemented directly here so that the convention is written out.
    """
    v = np.asarray(x, dtype=float)
    v = np.sort(v[~np.isnan(v)])
    n = len(v)
    if n == 0:
        return np.nan
    if n == 1:
        return float(v[0])
    pos = 100.0 * (np.arange(1, n + 1) - 0.5) / n
    if p <= pos[0]:
        return float(v[0])
    if p >= pos[-1]:
        return float(v[-1])
    return float(np.interp(p, pos, v))


def quintile_leg_masks(signal: np.ndarray, n_ptf: int = 5
                       ) -> tuple[np.ndarray, np.ndarray]:
    """
    KPP's bottom and top legs (decided 6 Oct 2026, "O: align").
    data/CorpBond_JF_public-1/cssort_sp.m lines 25 to 30 (file lines):
        loc1 = find(SORTSIG(t,loc)<=prctile(SORTSIG(t,loc),brk(1)));      bottom
        loc1 = find(SORTSIG(t,loc)>=prctile(SORTSIG(t,loc),brk(end-1)));  top
    with brk = 100/nptf : 100/nptf : 100, so for quintiles the bottom leg is
    every bond whose signal is <= the 20th percentile and the top leg every
    bond whose signal is >= the 80th percentile, the percentiles by MATLAB's
    prctile. The legs are equal weighted and can hold different numbers of
    bonds; with ties at the cut a leg can hold more than a fifth of the bonds.
    The earlier rule took floor(0.2 n) bonds a leg.

    Returns (bottom_mask, top_mask), boolean arrays aligned with signal. A
    missing signal is in neither leg.
    """
    s = np.asarray(signal, dtype=float)
    ok = ~np.isnan(s)
    if ok.sum() == 0:
        return np.zeros(len(s), bool), np.zeros(len(s), bool)
    step = 100.0 / n_ptf
    lo = matlab_prctile(s[ok], step)
    hi = matlab_prctile(s[ok], 100.0 - step)
    bottom = ok & (s <= lo)
    top = ok & (s >= hi)
    return bottom, top


# ---------------------------------------------------------------------------
# The four trading-strategy formulas, as pure functions.
#
# They were inline in pipeline.py, which is why they had no tests, which is why
# the transaction cost sat on the wrong turnover measure for three weeks. Each
# one carries the equation number it implements so a reader can check it against
# the paper without reading the surrounding loop.
# ---------------------------------------------------------------------------

# One-way transaction cost. KPP's text says "19 basis points" (Section V); their
# code charges 0.00189 (data/CorpBond_JF_public-1/JF2_turnover_calcs.m line 2,
# tcost = 0.00189). Decided 6 Oct 2026 ("O: align"): the code's value is used.
# Column and key names that say 19bp (ls_net_19bp, tangency_net_19bp) are kept.
TC_ONE_WAY = 18.9e-4


def weight_turnover(w_now: np.ndarray, w_prev: np.ndarray) -> float:
    """
    RAW turnover, the sum of absolute weight changes. KPP equation (12).

    This is the quantity the cost is charged on:
        r_p,t+1 = sum_i w_it r_i,t+1  -  18.9bps x sum_i |w_it - w_i,t-1|
    It is NOT the turnover KPP report in their tables; see reported_turnover.
    """
    return float(np.abs(np.asarray(w_now, dtype=float)
                        - np.asarray(w_prev, dtype=float)).sum())


def reported_turnover(raw: float, w_prev: np.ndarray) -> float:
    """
    KPP's REPORTED turnover statistic, equation (13): the raw sum of absolute
    weight changes divided by the PRIOR month's gross weight.

        Turnover = (1/T) sum_t [ sum_i |w_it - w_i,t-1| / sum_i |w_i,t-1| ]

    For a long-short book scaled to +1 long and -1 short the denominator is 2,
    which is why the reported figure is half the raw one there. Charging the
    cost on this normalised number understates it whenever gross weight exceeds
    one, which is the defect this function exists to keep separate.
    """
    den = float(np.abs(np.asarray(w_prev, dtype=float)).sum())
    return raw / den if den > 0 else float("nan")


def net_return(gross: float, raw_turnover: float,
               tc_one_way: float = TC_ONE_WAY) -> float:
    """Net return, KPP equation (12): gross minus cost on the RAW turnover."""
    return float(gross) - float(raw_turnover) * float(tc_one_way)


def smooth_weights(w: np.ndarray, sm_prev: np.ndarray, gamma: float) -> np.ndarray:
    """
    KPP equation (14), the weight-smoothing recursion:

        w~_t = (1 - gamma) w_t + gamma w~_{t-1}

    gamma = 0 returns w_t exactly, so gamma = 0 IS the estimated model and not a
    special case. gamma = 1 freezes the book at its previous smoothed weights.
    """
    g = float(gamma)
    return (1.0 - g) * np.asarray(w, dtype=float) + g * np.asarray(sm_prev,
                                                                   dtype=float)


def kpp_forward_costs(books: list, gross, tc: float = TC_ONE_WAY,
                      turnover_rule: str = "eq13") -> dict:
    """
    Turnover, cost and net return with the timing of KPP's code (ruling of 24 Oct 2026 15:01).

    data/CorpBond_JF_public-1/JF2_turnover_calcs.m:
      line 7        for t = 1:T-1
      line 11       loc = the bonds in the cross-section at t or at t+1
      line 28       a missing weight counts as zero (a bond not held, or no longer held: a sale)
      line 29       absdeltaw(t) = sum(abs(wgt(:,2) - wgt(:,1)))   the trade from month t to month t+1
      line 30       abssum(t)    = sum(abs(wgt(:,1)))              the book held in month t
      lines 33-34   months kept: absdeltaw, abssum and the portfolio returns finite
      lines 39-42   turnover = nanmean over those months of absdeltaw(t) ./ abssum(t)   (KPP eq. 13)
      lines 43-48   net Sharpe = sqrt(12) * mean(R(t) - absdeltaw(t) * tcost) / std(R(t)), same months
    So month t's net return is its gross return minus the cost of the trade from t to t+1: the first book
    is never charged for being built, and the last month (no trade after it) has no net return.

    books : list of pd.Series (weight by bond id), one per month in order, the book HELD in that month.
            The weights are on whatever base the caller chose (scaled weights or dollar positions); the
            cost base is the caller's decision ('COST: scaled', ruling of 16 Oct 2026; kept 24 Oct 2026).
    gross : the gross return of each month, same length as books.
    turnover_rule : 'eq13' (the code, lines 39 to 42) or 'half_raw' (before 24 Oct 2026, the scaled-weight
            turnover under smoothing was the mean of absdeltaw divided by 2; pipeline --smooth-turnover-half-raw).

    Returns a dict. Arrays cover the months t0 .. T-1 (length n - 1): gross, net, absdeltaw, abssum, turnover,
    keep (the months of lines 33 to 34). Scalars: turnover_mean, absdeltaw_mean, net_sharpe, n_months.
    """
    g = np.asarray(gross, dtype=float)
    if len(books) != len(g):
        raise ValueError("kpp_forward_costs: one gross return per book is required")
    n = len(books)
    absdeltaw = np.full(max(n - 1, 0), np.nan)
    abssum = np.full(max(n - 1, 0), np.nan)
    for t in range(n - 1):
        a, b = books[t], books[t + 1]
        idx = a.index.union(b.index)
        wa = a.reindex(idx).fillna(0.0).to_numpy(dtype=float)
        wb = b.reindex(idx).fillna(0.0).to_numpy(dtype=float)
        absdeltaw[t] = float(np.abs(wb - wa).sum())
        abssum[t] = float(np.abs(wa).sum())
    g0 = g[:-1] if n else g
    keep = np.isfinite(absdeltaw) & np.isfinite(abssum) & np.isfinite(g0)
    with np.errstate(divide="ignore", invalid="ignore"):
        turnover = absdeltaw / abssum
    net = g0 - absdeltaw * float(tc)
    if keep.any():
        if turnover_rule == "eq13":
            to_mean = float(np.nanmean(turnover[keep]))
        elif turnover_rule == "half_raw":
            to_mean = float(np.mean(absdeltaw[keep])) / 2.0
        else:
            raise ValueError(f"turnover_rule must be eq13 or half_raw, not {turnover_rule!r}")
        ad_mean = float(np.mean(absdeltaw[keep]))
    else:
        to_mean = ad_mean = float("nan")
    ns = (annualised_net_sharpe(net[keep], g0[keep]) if keep.sum() >= 2 else float("nan"))
    return {"gross": g0, "net": net, "absdeltaw": absdeltaw, "abssum": abssum, "turnover": turnover,
            "keep": keep, "turnover_mean": to_mean, "absdeltaw_mean": ad_mean, "net_sharpe": float(ns),
            "n_months": int(keep.sum())}


def kpp_smooth_books(targets: list, universes: list, gamma: float,
                     exit_rule: str = "liquidate") -> list:
    """
    KPP equation (14) as their code runs it, for either portfolio (ruling of 24 Oct 2026 15:01).

    data/CorpBond_JF_public-1/Table_8.m lines 48 to 81 (tangency 49 to 64, spread 66 to 81):
      first usable month (lines 54-55, 71-72): the smoothed book is the target book;
      later months (lines 50, 57-59; 67, 74-76): for the bonds in the cross-section at t-1 or t,
          w~_t = gamma * w~_{t-1} + (1 - gamma) * w_t, a missing previous weight counting 0 (lines 58, 75);
      a bond outside month t's cross-section has a missing target (Tan_wt is set only on month t's bonds,
      Table_4.m line 209; Spread_wt is 0 on the cross-section and missing elsewhere, Table_4.m lines 312
      to 315), so its smoothed weight is missing: it is SOLD (lines 62-63, 79-80 earn only finite weights;
      JF2_turnover_calcs.m lines 28-29 count the sale). This is exit_rule 'liquidate', the default.
      'carry' (the rule before 24 Oct 2026, decision smoothing_exit_rule, 25 Sep 2026; pipeline
      --smooth-exit-rule carry): the bond's target counts 0 and it keeps gamma times its previous weight.

    targets   : list of pd.Series, the target weight of each bond in month k; a bond of month k's
                cross-section that is not in the Series has target 0 (the spread portfolio's middle bonds).
    universes : list of index-likes, the bonds in month k's cross-section.
    Returns the list of smoothed books (pd.Series by bond id), zero weights dropped (they hold nothing).
    """
    if exit_rule not in ("liquidate", "carry"):
        raise ValueError(f"exit_rule must be liquidate or carry, not {exit_rule!r}")
    out, prev = [], None
    for w, u in zip(targets, universes):
        w = w[~w.index.duplicated()]
        if prev is None:
            sm = w.copy()                                   # w~_0 = w_1 (Table_8.m lines 55, 72)
        else:
            idx = w.index.union(prev.index)
            sm = pd.Series(smooth_weights(w.reindex(idx).fillna(0.0).to_numpy(dtype=float),
                                          prev.reindex(idx).fillna(0.0).to_numpy(dtype=float), gamma),
                           index=idx)
            if exit_rule == "liquidate":
                sm = sm[sm.index.isin(pd.Index(u))]
        sm = sm[sm != 0.0]
        out.append(sm)
        prev = sm
    return out


TANGENCY_TARGET_VOL_MONTHLY = 0.01   # KPP Table_4.m line 203: "target 1% per month"


def _ridged(sigma: np.ndarray, ridge: float) -> np.ndarray:
    """sigma + ridge * I * trace(sigma) / K: the ridge is a fraction of the
    average diagonal, so it is scale free."""
    s = np.atleast_2d(np.asarray(sigma, dtype=float))
    if ridge:
        s = s + ridge * np.eye(s.shape[0]) * np.trace(s) / s.shape[0]
    return s


def _solve(s: np.ndarray, mu: np.ndarray) -> np.ndarray:
    try:
        return np.linalg.solve(s, mu)
    except np.linalg.LinAlgError:
        return np.linalg.pinv(s) @ mu


def tangency_weights(mu: np.ndarray, sigma: np.ndarray, ridge: float = 0.0,
                     target_vol: float = TANGENCY_TARGET_VOL_MONTHLY) -> np.ndarray:
    """
    KPP's tangency weights on the factors (decided 6 Oct 2026, "O: align").
    data/CorpBond_JF_public-1/tanptfnext.m, with rf = 0:
        tw = S^-1 mu / (iota' S^-1 mu)      weights summing to one
        if tw' mu < 0, tw = -tw             sign so that the mean is positive
        scale = targetvol / sqrt(tw' S tw)  then tw = tw * scale
    called with targetvol = 0.01 (Table_4.m line 203, "target 1% per month").
    So the book is scaled to a 1 percent monthly volatility under the training
    covariance; its gross leverage changes from month to month.

    The ridge is added as a fraction of the average diagonal (scale free) and
    the same ridged matrix is used for the solve and for the volatility.
    Returns NaN weights when the solution is not finite or has zero variance.
    The earlier rule, unit gross leverage, is tangency_weights_unit_gross.
    """
    mu = np.asarray(mu, dtype=float)
    s = _ridged(sigma, ridge)
    w = _solve(s, mu)
    denom = float(w.sum())                      # iota' S^-1 mu
    if not np.isfinite(denom) or denom == 0.0:
        return np.full_like(mu, np.nan)
    tw = w / denom
    if float(tw @ mu) < 0:
        tw = -tw
    var = float(tw @ s @ tw)
    if not np.isfinite(var) or var <= 0:
        return np.full_like(mu, np.nan)
    return tw * (float(target_vol) / np.sqrt(var))


def tangency_weights_unit_gross(mu: np.ndarray, sigma: np.ndarray,
                                ridge: float = 0.0) -> np.ndarray:
    """
    COMPARISON (the primary before 6 Oct 2026): tangency weights scaled to
    unit GROSS leverage.

        w propto Sigma^-1 mu,   then  w <- w / sum_i |w_i|

    The ridge is as in tangency_weights. Kept so that the effect of KPP's
    1 percent volatility scaling on the turnover and the net Sharpe can be
    measured against it (results fields tangency_*_unit_gross).
    """
    mu = np.asarray(mu, dtype=float)
    s = _ridged(sigma, ridge)
    w = _solve(s, mu)
    gross = np.abs(w).sum()
    if not np.isfinite(gross) or gross <= 0:
        return np.full_like(mu, np.nan)
    return w / gross


def ledoit_wolf_covariance(F: np.ndarray) -> tuple[np.ndarray, float]:
    """
    Ledoit and Wolf (2004, J. Multivariate Analysis) linear shrinkage of the
    sample covariance towards a scaled identity, mu * I with mu = trace(S)/K.
    F is K x T (factors in rows, months in columns), as the pipeline holds it.
    Returns the shrunk matrix and the shrinkage intensity delta in [0, 1].

    A COMPARISON to the sample covariance that
    KPP use ("an expanding history of IPCA factor returns to calculate the
    factors' covariance matrix and means", p.1976). With K = 5 factors and 36
    to 200 months the sample matrix is well conditioned, so delta is expected
    to be small; the point of reporting it is to show that the tangency Sharpe
    ratio does not rest on an ill-conditioned inverse.
    """
    X = np.asarray(F, dtype=float)
    K, T = X.shape
    Xc = X - X.mean(axis=1, keepdims=True)
    S = Xc @ Xc.T / T
    mu = np.trace(S) / K
    target = mu * np.eye(K)
    d2 = float(np.sum((S - target) ** 2)) / K
    b2bar = 0.0
    for t in range(T):
        x = Xc[:, t:t + 1]
        b2bar += float(np.sum((x @ x.T - S) ** 2))
    b2bar = b2bar / (T ** 2) / K
    b2 = min(b2bar, d2)
    delta = 0.0 if d2 <= 0 else b2 / d2
    return delta * target + (1.0 - delta) * S, float(delta)
