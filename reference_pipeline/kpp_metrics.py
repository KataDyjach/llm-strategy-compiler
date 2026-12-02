"""
KPP's four fit statistics, on both sets of test assets.

Equations transcribed verbatim from Kelly, Palhares and Pruitt (2023), p.1975-1976:

  (6)  Total R2      = 1 - SUM_{i,t}(r_{i,t+1} - b_{i,t}'f_{t+1})^2 / SUM_{i,t} r_{i,t+1}^2

  (7)  Time Series R2 = (1 / SUM_i T_i) * SUM_i T_i * R2_i,
       where R2_i    = 1 - SUM_t(r_{i,t+1} - b'f)^2 / SUM_t r_{i,t+1}^2
       "Because individual bonds differ in their number of nonmissing time-series
        observations (Ti), we report the weighted-average time-series R2."

  (8)  Cross Section R2 = (1 / T) * SUM_t R2_t,
       where R2_t    = 1 - SUM_i(r_{i,t+1} - b'f)^2 / SUM_i r_{i,t+1}^2
       "the time-series average of cross-sectional regressions each period."

  (9)  Relative Pricing Error = SUM_i alpha_i^2 / SUM_i rbar_i^2,
       where alpha_i = (1/T_i) SUM_t (r_{i,t+1} - b'f)   the average time-series error
             rbar_i  = (1/T_i) SUM_t  r_{i,t+1}          the average excess return
       "the framework represents a better asset pricing model when the relative
        pricing error value is LOWER."  (so this is an error, not a fit)

The denominators are never demeaned. KPP p.1975: "Note that the denominator is the
sum of squared returns without demeaning. Gu, Kelly, and Xiu (2020) point out that
out-of-sample comparison of fits against historical mean returns is flawed ...
Benchmarking the R2 against a mean of zero is a simple way to avoid this pitfall."

TEST ASSETS. KPP report every statistic on two sets, Panel A and Panel B of their
Tables III, IV, V, VI, X and XII:
  A. individual bonds
  B. characteristic-managed portfolios, x_{l,t+1} = (1/N_t) * SUM_i z_{l,i,t} r_{i,t+1}

Self-test: python3 reference_pipeline/kpp_metrics.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def fit_metrics(actual, fitted, asset, period) -> dict:
    """
    KPP equations (6) to (9) for one set of test assets.

    actual  realised return r_{i,t+1}
    fitted  model return b_{i,t}'f_{t+1}
    asset   asset identifier i
    period  period identifier t

    All four are returned as percentages, as KPP report them.
    """
    d = pd.DataFrame({"a": np.asarray(actual, dtype=float),
                      "f": np.asarray(fitted, dtype=float),
                      "i": np.asarray(asset),
                      "t": np.asarray(period)}).dropna()
    if d.empty:
        # counts are counts, not statistics: an empty panel has zero of each,
        # and returning NaN there made the edge-case test read as a failure.
        out = {k: float("nan") for k in
               ("total_r2", "ts_r2", "cs_r2", "rel_pricing_error")}
        out.update({k: 0 for k in ("n_obs", "n_assets", "n_periods")})
        return out
    d["e"] = d["a"] - d["f"]

    # (6) total
    total_r2 = 1.0 - (d["e"] ** 2).sum() / (d["a"] ** 2).sum()

    # (7) time-series, weighted by T_i
    g = d.groupby("i", sort=False)
    sse_i, sst_i, t_i = g["e"].apply(lambda s: (s ** 2).sum()), \
                        g["a"].apply(lambda s: (s ** 2).sum()), g.size()
    ok = sst_i > 0
    r2_i = 1.0 - sse_i[ok] / sst_i[ok]
    ts_r2 = float((t_i[ok] * r2_i).sum() / t_i[ok].sum()) if ok.any() else float("nan")

    # (8) cross-section, simple average over periods
    h = d.groupby("t", sort=False)
    sse_t, sst_t = h["e"].apply(lambda s: (s ** 2).sum()), h["a"].apply(lambda s: (s ** 2).sum())
    okt = sst_t > 0
    cs_r2 = float((1.0 - sse_t[okt] / sst_t[okt]).mean()) if okt.any() else float("nan")

    # (9) relative pricing error
    alpha_i, rbar_i = g["e"].mean(), g["a"].mean()
    denom = (rbar_i ** 2).sum()
    rpe = float((alpha_i ** 2).sum() / denom) if denom > 0 else float("nan")

    return {"total_r2": 100.0 * float(total_r2),
            "ts_r2": 100.0 * ts_r2,
            "cs_r2": 100.0 * cs_r2,
            "rel_pricing_error": 100.0 * rpe,
            "n_obs": int(len(d)),
            "n_assets": int(d["i"].nunique()),
            "n_periods": int(d["t"].nunique())}


def fit_metrics_their_code(actual, fitted, asset, period, min_t: int = 36, min_n: int = 5) -> dict:
    """
    Total, time-series and cross-section R2 as KPP's public code computes them:
      r2_ts.m: R2_i = 1 - SUM_t e^2 / SUM_t r^2 per asset, kept if N_i > min_t, weighted by N_i;
      r2_cs.m: R2_t = 1 - SUM_i e^2 / SUM_i r^2 per month, kept if T_t > min_n, weighted by T_t;
      Table_4.m lines 68-70: R2wgt = 'obs', minN = 5, minT = 36. Percentages.
    And the relative pricing error as their code computes it, alphanorm.m lines 15 to 29, called with R2wgt = 'obs' and minT at JF2_report_results.m lines 7
    and 15 (minT = 36, Table_4.m line 70):
      a_i = mean over t of (r - fit), rbar_i = mean over t of r, per asset;
      kept if N_i > min_t (more than 36 months); weights w_i = N_i / SUM N_i;
      RPE = SUM_i w_i a_i^2 / SUM_i w_i rbar_i^2.
    The paper's equation 9 (all assets, unweighted) is fit_metrics' rel_pricing_error, reported beside it.
    """
    d = pd.DataFrame({"a": np.asarray(actual, dtype=float), "f": np.asarray(fitted, dtype=float),
                      "i": np.asarray(asset), "t": np.asarray(period)}).dropna()
    if d.empty:
        return {"total_r2": float("nan"), "ts_r2": float("nan"), "cs_r2": float("nan"), "min_t": min_t, "min_n": min_n}
    d["e2"], d["a2"] = (d["a"] - d["f"]) ** 2, d["a"] ** 2
    total = 1.0 - d["e2"].sum() / d["a2"].sum()
    gi = d.groupby("i", sort=False).agg(e2=("e2", "sum"), a2=("a2", "sum"), n=("e2", "size"))
    gi = gi[gi["n"] > min_t]
    ts = float(((1.0 - gi["e2"] / gi["a2"]) * gi["n"]).sum() / gi["n"].sum()) if len(gi) else float("nan")
    gt = d.groupby("t", sort=False).agg(e2=("e2", "sum"), a2=("a2", "sum"), n=("e2", "size"))
    gt = gt[gt["n"] > min_n]
    cs = float(((1.0 - gt["e2"] / gt["a2"]) * gt["n"]).sum() / gt["n"].sum()) if len(gt) else float("nan")
    # alphanorm.m lines 15 to 29
    d["e"] = d["a"] - d["f"]
    ga = d.groupby("i", sort=False).agg(ai=("e", "mean"), ri=("a", "mean"), n=("e", "size"))
    ga = ga[ga["n"] > min_t]                                     # line 18 to 20: Ni > minN
    if len(ga):
        wi = ga["n"] / ga["n"].sum()                             # line 28: wi = Ni / sum(Ni)
        den = float(((ga["ri"] ** 2) * wi).sum())
        rpe = float(((ga["ai"] ** 2) * wi).sum() / den) if den > 0 else float("nan")   # line 29
    else:
        rpe = float("nan")
    return {"total_r2": 100.0 * float(total), "ts_r2": 100.0 * ts, "cs_r2": 100.0 * cs,
            "rel_pricing_error": 100.0 * rpe,
            "assets_kept": int(len(gi)), "periods_kept": int(len(gt)), "min_t": min_t, "min_n": min_n}


def managed_portfolios(actual, fitted, period, Z, char_names) -> pd.DataFrame:
    """
    Characteristic-managed portfolios, KPP's x_t.

    For each period t and characteristic l:
        x_actual[l,t] = (1/N_t) * SUM_i z[l,i,t] * r[i,t+1]
        x_fitted[l,t] = (1/N_t) * SUM_i z[l,i,t] * fitted[i,t+1]

    Z is the (n_obs, n_chars) instrument matrix ALREADY rank-standardised to
    [-0.5, 0.5], i.e. exactly the matrix handed to the estimator. Returns a long
    frame with columns (t, i, a, f) where the "asset" is the characteristic, so
    the result drops straight into fit_metrics.
    """
    a = np.asarray(actual, dtype=float)
    f = np.asarray(fitted, dtype=float)
    Z = np.asarray(Z, dtype=float)
    t = np.asarray(period)
    rows = []
    for tt in pd.unique(t):
        m = t == tt
        n = m.sum()
        if n == 0:
            continue
        za, zf = Z[m].T @ a[m] / n, Z[m].T @ f[m] / n
        for l, name in enumerate(char_names):
            rows.append((tt, name, za[l], zf[l]))
    return pd.DataFrame(rows, columns=["t", "i", "a", "f"])


# Which relative pricing error is the headline, as KPP's MATLAB code:
# 'code' = alphanorm.m lines 15 to 29 (assets with more than 36 months, weighted by months), the default;
# 'eq9' = the paper's equation 9 (all assets, unweighted), the alternative, selected by
# reference_pipeline/pipeline.py --rpe-headline eq9. Both values are always computed and written.
RPE_HEADLINE = "code"


def report(actual, fitted, asset, period, Z=None, char_names=None, label="") -> dict:
    """Both panels, printed in KPP's layout. The headline time-series and
    cross-section R2 are KPP's code's (fit_metrics_their_code: r2_ts.m, r2_cs.m); the paper's equations 7 and 8
    (fit_metrics) are reported beside them. Total R2 is the same in both. The relative pricing error is NOT the
    same in both: KPP's code (alphanorm.m lines 15
    to 29) keeps assets with more than 36 months and weights them by months, equation 9 keeps every asset
    unweighted. On Kelly and Pruitt's panel the two give 77.92 and 64.00 per cent (their Table VI prints 77.9;
    data/_build/audit_strategy_o2_2026-10-24/rpe_kpcode.log). The code's value is the
    headline (their_code[...]["rel_pricing_error"]), equation 9 is reported beside it (RPE_HEADLINE)."""
    out = {"individual_bonds": fit_metrics(actual, fitted, asset, period)}
    out["their_code"] = {"individual_bonds": fit_metrics_their_code(actual, fitted, asset, period)}
    if Z is not None and char_names is not None:
        mp = managed_portfolios(actual, fitted, period, Z, char_names)
        out["managed_portfolios"] = fit_metrics(mp["a"], mp["f"], mp["i"], mp["t"])
        out["their_code"]["managed_portfolios"] = fit_metrics_their_code(mp["a"], mp["f"], mp["i"], mp["t"])

    w = 26
    print(f"\n  {label}KPP fit statistics (percentages); paper's equations 6 to 9 (reported beside the headline below)")
    print(f"  {'':<{w}}{'individual bonds':>20}{'managed portfolios':>22}")
    for key, name in (("total_r2", "Total R2"), ("ts_r2", "Time-Series R2"),
                      ("cs_r2", "Cross-Section R2"),
                      ("rel_pricing_error", "Relative pricing error")):
        b = out["individual_bonds"][key]
        p = out.get("managed_portfolios", {}).get(key, float("nan"))
        print(f"  {name:<{w}}{b:>20.1f}{p:>22.1f}")
    b = out["individual_bonds"]
    print(f"  {'obs / assets / periods':<{w}}"
          f"{b['n_obs']:,} / {b['n_assets']:,} / {b['n_periods']:,}")
    tc = out["their_code"]
    print("  HEADLINE (decision 'R2: code', 13 Oct 2026): as KPP's code computes them (r2_ts.m, r2_cs.m: assets "
          "with more than 36 months, months weighted by bonds)")
    for key, name in (("total_r2", "Total R2"), ("ts_r2", "Time-Series R2"), ("cs_r2", "Cross-Section R2")):
        print(f"  {name:<{w}}{tc['individual_bonds'][key]:>20.1f}"
              f"{tc.get('managed_portfolios', {}).get(key, float('nan')):>22.1f}")
    # the relative pricing error as alphanorm.m lines 15 to 29 is the headline
    _rpe_lab = ("HEADLINE, alphanorm.m (ruling of 24 Oct 2026)" if RPE_HEADLINE == "code"
                else "comparison, alphanorm.m (headline: equation 9, --rpe-headline eq9)")
    print(f"  {'Relative pricing error':<{w}}{tc['individual_bonds']['rel_pricing_error']:>20.1f}"
          f"{tc.get('managed_portfolios', {}).get('rel_pricing_error', float('nan')):>22.1f}   {_rpe_lab}")
    print(f"  {'assets kept':<{w}}{tc['individual_bonds']['assets_kept']:>20,}")
    return out


def _self_test() -> None:
    """Three cases where the right answer is known by construction."""
    rng = np.random.default_rng(0)
    n_t, n_i = 60, 200
    t = np.repeat(np.arange(n_t), n_i)
    i = np.tile(np.arange(n_i), n_t)

    # 1. perfect fit -> every R2 is 100, pricing error 0
    a = rng.normal(size=n_t * n_i)
    m = fit_metrics(a, a, i, t)
    assert abs(m["total_r2"] - 100) < 1e-8, m
    assert abs(m["ts_r2"] - 100) < 1e-8, m
    assert abs(m["cs_r2"] - 100) < 1e-8, m
    assert m["rel_pricing_error"] < 1e-8, m
    print("  [1/3] perfect fit            total/ts/cs = 100.0, RPE = 0.0   OK")

    # 2. zero fit -> every R2 is 0; RPE = SUM rbar^2 / SUM rbar^2 = 100
    m = fit_metrics(a, np.zeros_like(a), i, t)
    assert abs(m["total_r2"]) < 1e-8, m
    assert abs(m["ts_r2"]) < 1e-8, m
    assert abs(m["cs_r2"]) < 1e-8, m
    assert abs(m["rel_pricing_error"] - 100) < 1e-8, m
    print("  [2/3] zero fit               total/ts/cs = 0.0, RPE = 100.0   OK")

    # 3. hand-checked two-asset, two-period case
    #    a = [2, 4, 6, 8], f = [1, 3, 5, 7]; every error is 1
    #    total = 1 - 4/120 = 0.966667
    #    asset 0: obs (2,1),(6,5) -> 1 - 2/40 = 0.95
    #    asset 1: obs (4,3),(8,7) -> 1 - 2/80 = 0.975   ts = mean = 0.9625
    #    period 0: (2,1),(4,3)    -> 1 - 2/20 = 0.90
    #    period 1: (6,5),(8,7)    -> 1 - 2/100 = 0.98   cs = mean = 0.94
    #    alpha_i = 1 each; rbar = (4, 6) -> RPE = 2/52 = 0.0384615
    m = fit_metrics([2, 4, 6, 8], [1, 3, 5, 7], [0, 1, 0, 1], [0, 0, 1, 1])
    for k, want in (("total_r2", 96.6667), ("ts_r2", 96.25),
                    ("cs_r2", 94.0), ("rel_pricing_error", 3.84615)):
        assert abs(m[k] - want) < 1e-3, (k, m[k], want)
    print("  [3/3] hand-checked 2x2       total 96.67, ts 96.25, cs 94.00, RPE 3.85   OK")

    # managed portfolios: a constant instrument reproduces the equal-weighted mean
    Z = np.ones((n_t * n_i, 1))
    mp = managed_portfolios(a, a, t, Z, ["constant"])
    assert len(mp) == n_t and np.allclose(mp["a"].values,
                                          pd.Series(a).groupby(t).mean().values)
    print("  [4/4] managed portfolio      constant instrument = equal-weighted mean   OK")
    print("\n  all self-tests passed")


if __name__ == "__main__":
    _self_test()
