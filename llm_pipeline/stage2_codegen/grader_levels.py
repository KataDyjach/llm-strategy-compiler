"""C3 at levels L2 to L5: pure comparison functions, graded against the oracle's own files of the same oracle, with the
same element rule at every level. The element rule: two values match when |ours - oracle| <= 1e-8 + 1e-5 x |oracle| (numpy's default); a
value missing on one side only is a difference.

L2  prepared panel: the same (cusip, date) keys (no key may be missing or extra) and, in every column the oracle's file has, at
    least 99.9 percent of the values matching.
L3  out-of-sample fit: the fitted value of every bond-month (the oracle's _oos_fit.parquet: cusip, date, actual, fitted), at least
    99.9 percent matching, the out-of-sample total R2 (KPP equation 6, reference_pipeline/kpp_metrics.fit_metrics) within
    0.001 (as a fraction), and, when both Gamma files are given, Gamma_beta of every refit up to sign and rotation (orthogonal
    Procrustes after aligning the instruments by name) within 1e-4.
L4  strategy: the monthly long-short gross, net and turnover series and the tangency gross and net series by the element rule,
    every month (turnover month by month, the mean kept beside it); the gross and net Sharpe ratios
    within 0.005; the mean turnover within 0.005. No bootstrap gate.
The in-sample outputs of L3 and the smoothing table of L4 are held to the rule of the monthly outputs: the in-sample
    fitted values at least 99.9 percent matching by the element rule, the in-sample Gamma up to sign and rotation within 1e-4,
    and every gross Sharpe ratio, net Sharpe ratio and turnover of the smoothing table matching by the element rule (a
    tolerance of 0.005 would pass a wrong divisor of the gross Sharpe ratio, a difference of 0.0043 for the spread portfolio).
Structure: every keyed table must have non-null, unique keys and the same key set as the reference
    (key_structure); a structural failure fails the grade and, at L5, comes before the band verdict.
L5  end to end: as L4, on the output of the chained modules.
Each function returns a grade dict with outcome 'equivalent' or 'ran_but_wrong', the failing checks, and counts; no bond is named
and no oracle value is quoted, so the dict can be fed back to the model as it is.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RTOL, ATOL, SHARE = 1e-5, 1e-8, 0.999
SHARPE_TOL, TURNOVER_TOL, R2_TOL = 0.005, 0.005, 0.001
from llm_pipeline.stage2_codegen.levels import L4_SERIES  # noqa: E402  (the one list, turnover included)
FACTOR_TOL = 1e-3                                           # factor_consistency: relative distance per refit


def key_structure(ours: pd.DataFrame, oracle: pd.DataFrame, keys: list, name: str) -> list:
    """The structural checks of a keyed table: no missing key, no duplicated key in the result, and the same key set
    as the reference (no reference row missing, no extra row). Returns the failures, counts only."""
    failed = []
    g = ours[keys]
    nn = int(g.isna().any(axis=1).sum())
    if nn:
        failed.append(f"{name}: {nn:,} rows with a missing key")
    dup = int(g.duplicated().sum())
    if dup:
        failed.append(f"{name}: {dup:,} duplicated key rows")
    m = oracle[keys].drop_duplicates().merge(g.drop_duplicates(), on=keys, how="outer", indicator=True)
    missing, extra = int((m["_merge"] == "left_only").sum()), int((m["_merge"] == "right_only").sum())
    if missing or extra:
        failed.append(f"{name}: row set {missing:,} reference rows missing, {extra:,} extra")
    return failed


def _match(ours: np.ndarray, oracle: np.ndarray) -> np.ndarray:
    o, g = np.asarray(oracle, float), np.asarray(ours, float)
    both = ~np.isnan(o) & ~np.isnan(g)
    ok = np.isnan(o) & np.isnan(g)
    ok[both] = np.abs(g[both] - o[both]) <= ATOL + RTOL * np.abs(o[both])
    return ok


def _keys(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["cusip"] = d["cusip"].astype(str)
    d["date"] = pd.to_datetime(d["date"]) + pd.offsets.MonthEnd(0)
    return d


def grade_l2(ours: pd.DataFrame, oracle: pd.DataFrame) -> dict:
    o, g = _keys(oracle), _keys(ours)
    if g.duplicated(["cusip", "date"]).any():
        return {"outcome": "ran_but_wrong", "failed": ["unique keys"], "duplicated_keys": int(g.duplicated(["cusip", "date"]).sum())}
    m = o.merge(g, on=["cusip", "date"], how="outer", suffixes=("_o", "_g"), indicator=True)
    missing, extra = int((m["_merge"] == "left_only").sum()), int((m["_merge"] == "right_only").sum())
    cols = [c for c in oracle.columns if c not in ("cusip", "date")]
    shares, failed = {}, []
    for c in cols:
        if c not in ours.columns:
            shares[c] = 0.0
            failed.append(f"column {c} missing")
            continue
        both = m[m["_merge"] == "both"]
        oc, gc = pd.to_numeric(both[f"{c}_o"], errors="coerce"), pd.to_numeric(both[f"{c}_g"], errors="coerce")
        shares[c] = float(_match(gc.to_numpy(float), oc.to_numpy(float)).mean()) if len(both) else 0.0
        if shares[c] < SHARE:
            failed.append(f"column {c}: {shares[c]:.4%} of values match (needs {SHARE:.1%})")
    if missing or extra:
        failed.insert(0, f"row set: {missing:,} bond-months of the reference missing, {extra:,} extra")
    return {"outcome": "equivalent" if not failed else "ran_but_wrong", "failed": failed, "rows_reference": len(oracle),
            "rows_result": len(ours), "missing_rows": missing, "extra_rows": extra, "share_by_column": shares}


def _total_r2(fit: pd.DataFrame) -> float:
    sys.path.insert(0, str(ROOT / "reference_pipeline"))
    from kpp_metrics import fit_metrics
    f = _keys(fit)
    return float(fit_metrics(f["actual"], f["fitted"], f["cusip"], f["date"])["total_r2"]) / 100.0


def gamma_procrustes(ours: pd.DataFrame, oracle: pd.DataFrame, rotations: dict | None = None) -> dict:
    """TOL (a): Gamma_beta up to sign and rotation. Both frames long, as the oracle's _oos_gammas.parquet: refit_month,
    instrument, factor, gamma. For each refit both matrices are aligned by INSTRUMENT NAME (rows) and factor number, the orthogonal
    rotation R minimising ||G_ours R - G_oracle|| is found (SVD of G_ours' G_oracle), and the distance is ||G_ours R - G_oracle||_F
    / ||G_oracle||_F. Returns the largest distance over the refits both files hold and the refits only one holds."""
    out, worst = {}, 0.0
    go, gg = oracle.copy(), ours.copy()
    for d in (go, gg):
        d["refit_month"] = d["refit_month"].astype(str)
    structural = key_structure(gg, go, ["refit_month", "instrument", "factor"], "gammas")      # structure first
    if any("duplicated" in s or "missing key" in s for s in structural):
        return {"refits": 0, "max_distance": float("inf"), "refits_only_in_one": 0, "reason": "; ".join(structural), "structural": structural}
    common = sorted(set(go["refit_month"]) & set(gg["refit_month"]))
    for m in common:
        a = go[go["refit_month"] == m].pivot(index="instrument", columns="factor", values="gamma")
        b = gg[gg["refit_month"] == m].pivot(index="instrument", columns="factor", values="gamma")
        if set(a.index) != set(b.index) or a.shape != b.shape:
            return {"refits": len(common), "max_distance": float("inf"), "failed_refit": m, "reason": "instruments or factors differ"}
        b = b.loc[a.index, a.columns]
        u, _s, vt = np.linalg.svd(b.to_numpy(float).T @ a.to_numpy(float))
        dist = np.linalg.norm(b.to_numpy(float) @ (u @ vt) - a.to_numpy(float)) / np.linalg.norm(a.to_numpy(float))
        if rotations is not None:
            rotations[m] = u @ vt                       # ours Gamma @ R = reference Gamma, so f_ours = R f_reference
        worst = max(worst, float(dist))
    out.update({"refits": len(common), "refits_only_in_one": len(set(go["refit_month"]) ^ set(gg["refit_month"])),
                "max_distance": worst, "structural": structural})
    return out


def _fcols(df: pd.DataFrame) -> list:
    return sorted((c for c in df.columns if str(c).startswith("f") and str(c)[1:].isdigit()), key=lambda c: int(str(c)[1:]))


def factor_consistency(rotations: dict, ours_f: pd.DataFrame, ref_f: pd.DataFrame, ours_train: pd.DataFrame | None = None,
                       ref_train: pd.DataFrame | None = None) -> dict:
    """The factor realisations (date, f1 .. fK) and the training histories (date, position, f1 .. fK) must agree
    with the reference up to the rotation of each refit: f_ours(t) = R_t f_reference(t), R_t from gamma_procrustes of the refit
    that predicts month t (refit_month YYYY-MM). Relative distance per refit (Frobenius over its rows) <= FACTOR_TOL. A month
    without a rotation, a month set or K that differs, or duplicated keys is a failure."""
    failed, worst = [], 0.0
    for name, a, b, keys in (("factors_oos", ours_f, ref_f, ["date"]), ("train_factors", ours_train, ref_train, ["date", "position"])):
        if b is None:
            continue
        if a is None:
            failed.append(f"{name}: file missing"); continue
        a, b = a.copy(), b.copy()
        for d in (a, b):
            d["date"] = pd.to_datetime(d["date"]) + pd.offsets.MonthEnd(0)
        fa, fb = _fcols(a), _fcols(b)
        if fa != fb:
            failed.append(f"{name}: factor columns {fa} differ from the reference's {fb}"); continue
        structural = key_structure(a, b, keys, name)
        if structural:
            failed.extend(structural); continue
        m = b.merge(a, on=keys, suffixes=("_o", "_g"))
        for month, grp in m.groupby(m["date"].dt.strftime("%Y-%m")):
            R = rotations.get(month)
            if R is None:
                failed.append(f"{name}: no refit rotation for month {month}"); continue
            fo = grp[[f"{c}_o" for c in fb]].to_numpy(float)
            fg = grp[[f"{c}_g" for c in fb]].to_numpy(float)
            if not np.all(np.isfinite(fo)):                 # the reference itself: a benchmark fault, named as such
                failed.append(f"{name}: BENCHMARK FAULT, the reference holds a non-finite value in month {month}"); continue
            if not np.all(np.isfinite(fg)):                 # NaN factors would pass through max(0, nan)
                failed.append(f"{name}: non-finite values in month {month}"); continue
            dist = float(np.linalg.norm(fg - fo @ np.asarray(R).T) / max(np.linalg.norm(fo), 1e-12))
            if not np.isfinite(dist):
                failed.append(f"{name}: non-finite distance in month {month}"); continue
            worst = max(worst, dist)
    if worst > FACTOR_TOL:
        failed.append(f"factors: largest relative distance from the rotated reference {worst:.2e} (allowed {FACTOR_TOL})")
    return {"failed": failed, "max_relative_distance": worst}


STATS = ("total_r2", "ts_r2", "cs_r2", "rel_pricing_error")


def table4_stats(fit: pd.DataFrame, panel: pd.DataFrame) -> dict:
    """KPP Table IV's eight statistics (percentages) as the oracle reports them: fit has cusip, date, actual, fitted;
    panel is the prepared panel (the instruments on the row of the predicted month); the constant is the 30th instrument."""
    sys.path.insert(0, str(ROOT / "reference_pipeline"))
    import kpp_metrics
    from llm_pipeline.stage2_codegen.levels import CHAR_COLS
    d = fit.merge(_keys(panel)[["cusip", "date", *CHAR_COLS]], on=["cusip", "date"], how="inner").dropna(subset=["actual", "fitted"])
    Z = np.column_stack([d[CHAR_COLS].to_numpy(float), np.ones(len(d))])
    bonds = kpp_metrics.fit_metrics_their_code(d["actual"], d["fitted"], d["cusip"], d["date"])
    mp = kpp_metrics.managed_portfolios(d["actual"], d["fitted"], d["date"], Z, list(CHAR_COLS) + ["const"])
    ports = kpp_metrics.fit_metrics_their_code(mp["a"], mp["f"], mp["i"], mp["t"])
    return {f"bonds_{k}": float(bonds[k]) for k in STATS} | {f"portfolios_{k}": float(ports[k]) for k in STATS}


def grade_l3(ours: pd.DataFrame, oracle: pd.DataFrame, ours_gammas: pd.DataFrame | None = None,
             oracle_gammas: pd.DataFrame | None = None, panel: pd.DataFrame | None = None,
             in_sample: pd.DataFrame | None = None, in_sample_ref: pd.DataFrame | None = None,
             in_sample_gammas: pd.DataFrame | None = None, in_sample_gammas_ref: pd.DataFrame | None = None,
             factors: pd.DataFrame | None = None, factors_ref: pd.DataFrame | None = None,
             train: pd.DataFrame | None = None, train_ref: pd.DataFrame | None = None,
             prepared: pd.DataFrame | None = None) -> dict:
    """prepared: the level's input panel for the copied-field check (r_exc, scale_den); the prepared panel `panel` when None."""
    o, g = _keys(oracle), _keys(ours)
    structural = key_structure(g, o, ["cusip", "date"], "oos_predictions")         # structure first
    m = o.merge(g[["cusip", "date", "fitted"]], on=["cusip", "date"], how="left", suffixes=("_o", "_g"))
    share = float(_match(m["fitted_g"].to_numpy(float), m["fitted_o"].to_numpy(float)).mean()) if len(m) else 0.0
    r2_o = _total_r2(o)
    gg = o[["cusip", "date", "actual"]].merge(g[["cusip", "date", "fitted"]], on=["cusip", "date"], how="inner")
    r2_g = _total_r2(gg) if len(gg) else float("nan")
    failed = list(structural)
    if share < SHARE:
        failed.append(f"fitted values: {share:.4%} match (needs {SHARE:.1%})")
    # the copied fields are checked, actual against the reference, r_exc and scale_den against the prepared panel
    copied = {}
    _pref = prepared if prepared is not None else panel
    for c, ref in (("actual", o), ("r_exc", _pref), ("scale_den", _pref)):
        if ref is None or c not in ref.columns:
            continue
        if c not in g.columns:
            copied[c] = 0.0; failed.append(f"copied field {c} missing"); continue
        mc = _keys(ref)[["cusip", "date", c]].merge(g[["cusip", "date", c]], on=["cusip", "date"], how="inner", suffixes=("_o", "_g"))
        copied[c] = float(_match(mc[f"{c}_g"].to_numpy(float), mc[f"{c}_o"].to_numpy(float)).mean()) if len(mc) else 0.0
        if copied[c] < SHARE:
            failed.append(f"copied field {c}: {copied[c]:.4%} match the input (needs {SHARE:.1%})")
    if not (abs(r2_g - r2_o) <= R2_TOL):
        failed.append(f"out-of-sample total R2 differs by {abs(r2_g - r2_o):.4f} (allowed {R2_TOL})")
    share_e = None
    if "expected" in o.columns:                  # the per-bond expected-return grade
        if "expected" not in g.columns:
            share_e = 0.0
            failed.append("expected returns missing")
        else:
            me = o[["cusip", "date", "expected"]].merge(g[["cusip", "date", "expected"]], on=["cusip", "date"], how="left",
                                                       suffixes=("_o", "_g"))
            share_e = float(_match(me["expected_g"].to_numpy(float), me["expected_o"].to_numpy(float)).mean()) if len(me) else 0.0
            if share_e < SHARE:
                failed.append(f"expected returns: {share_e:.4%} match (needs {SHARE:.1%})")
    gam, fac, rot = None, None, {}
    if ours_gammas is not None and oracle_gammas is not None:     # same library and seed (IPCA a): Procrustes <= 1e-4
        gam = gamma_procrustes(ours_gammas, oracle_gammas, rot)
        structural += gam.get("structural", [])
        if not (gam["max_distance"] <= 1e-4) or gam["refits_only_in_one"]:
            failed.append(f"Gamma_beta: largest Procrustes distance {gam['max_distance']:.2e} (allowed 1e-4); "
                          f"{gam.get('refits_only_in_one', 0)} refits in one file only")
        if factors_ref is not None and np.isfinite(gam["max_distance"]):      # rotation-aware factor check
            fac = factor_consistency(rot, factors, factors_ref, train, train_ref)
            failed += fac["failed"]
            structural += [s for s in fac["failed"] if "row set" in s or "duplicated" in s or "missing key" in s or "file missing" in s]
    t4 = None
    if panel is not None and len(gg):                # Table IV's eight statistics, each within R2_TOL (as a fraction)
        s_o = table4_stats(o[["cusip", "date", "actual", "fitted"]], panel)
        s_g = table4_stats(gg[["cusip", "date", "actual", "fitted"]], panel)
        t4 = {k: {"result": s_g[k], "reference": s_o[k], "difference": s_g[k] - s_o[k]} for k in s_o}
        for k, v in t4.items():
            if not (abs(v["difference"]) <= R2_TOL * 100):
                failed.append(f"Table IV statistic {k} differs by {abs(v['difference']):.3f} percentage points (allowed {R2_TOL * 100:.1f})")
    t3 = share_i = dist_i = None
    if in_sample_ref is not None:                       # KPP Table III, the in-sample fit on all sample months
        if in_sample is None or not {"cusip", "date", "fitted"} <= set(in_sample.columns):
            failed.append("in_sample_fit.parquet missing or without cusip, date, fitted")
        else:
            ri = _keys(in_sample_ref)
            _st = key_structure(_keys(in_sample), ri, ["cusip", "date"], "in_sample_fit")      # structure, panel or not
            structural += _st; failed += _st
            gi = ri[["cusip", "date", "actual"]].merge(_keys(in_sample)[["cusip", "date", "fitted"]], on=["cusip", "date"], how="inner")
            if len(gi) < len(ri):
                failed.append(f"in-sample fit: {len(ri) - len(gi):,} bond-months of the reference missing")
            if panel is not None:
                s_o, s_g = table4_stats(ri[["cusip", "date", "actual", "fitted"]], panel), table4_stats(gi, panel)
                t3 = {k: {"result": s_g[k], "reference": s_o[k], "difference": s_g[k] - s_o[k]} for k in s_o}
                for k, v in t3.items():
                    if not (abs(v["difference"]) <= R2_TOL * 100):
                        failed.append(f"Table III statistic {k} differs by {abs(v['difference']):.3f} percentage points (allowed {R2_TOL * 100:.1f})")
            fi = ri[["cusip", "date", "fitted"]].merge(_keys(in_sample)[["cusip", "date", "fitted"]], on=["cusip", "date"], how="left", suffixes=("_o", "_g"))
            share_i = float(_match(pd.to_numeric(fi["fitted_g"], errors="coerce").to_numpy(float), fi["fitted_o"].to_numpy(float)).mean()) if len(fi) else 0.0
            if share_i < SHARE:                         # every in-sample fitted value, by the element rule
                failed.append(f"in-sample fitted values: {share_i:.4%} within tolerance (required {SHARE:.1%})")
            if "actual" not in in_sample.columns:       # the output rule asks for it
                failed.append("in_sample_fit.parquet without actual")
            else:
                fa = ri[["cusip", "date", "actual"]].merge(_keys(in_sample)[["cusip", "date", "actual"]], on=["cusip", "date"], how="left", suffixes=("_o", "_g"))
                share_ia = float(_match(pd.to_numeric(fa["actual_g"], errors="coerce").to_numpy(float), fa["actual_o"].to_numpy(float)).mean()) if len(fa) else 0.0
                if share_ia < SHARE:
                    failed.append(f"in-sample actual values: {share_ia:.4%} within tolerance (required {SHARE:.1%})")
    t9 = None
    if in_sample_gammas_ref is not None:                # KPP Table IX, each instrument's row norm within 0.005
        need = {"instrument", "factor", "gamma"}
        if in_sample_gammas is None or not need <= set(in_sample_gammas.columns):
            failed.append("in_sample_gammas.parquet missing or without instrument, factor, gamma")
        else:
            _st = key_structure(in_sample_gammas.assign(instrument=in_sample_gammas["instrument"].astype(str), factor=pd.to_numeric(in_sample_gammas["factor"], errors="coerce")),   # a factor written as text is read as its number
                                in_sample_gammas_ref.assign(instrument=in_sample_gammas_ref["instrument"].astype(str), factor=pd.to_numeric(in_sample_gammas_ref["factor"], errors="coerce")),
                                ["instrument", "factor"], "in_sample_gammas")                                   # structure first
            structural += _st; failed += _st
            norm = lambda d: d.assign(gamma=pd.to_numeric(d["gamma"], errors="coerce") ** 2).groupby(d["instrument"].astype(str))["gamma"].mean() ** 0.5   # as printed: sqrt of the mean
            ro, rg = norm(in_sample_gammas_ref), norm(in_sample_gammas)
            t9 = {k: {"result": float(rg.get(k, float("nan"))), "reference": float(v)} for k, v in ro.items()}
            bad = [k for k, v in t9.items() if not (abs(v["result"] - v["reference"]) <= 0.005)]
            if bad:
                failed.append(f"Table IX importance: {len(bad)} of {len(t9)} instruments differ by more than 0.005")
            piv = lambda d: d.assign(instrument=d["instrument"].astype(str), factor=pd.to_numeric(d["factor"], errors="coerce"),
                                     gamma=pd.to_numeric(d["gamma"], errors="coerce")).pivot_table(index="instrument", columns="factor", values="gamma", aggfunc="first")
            ga = piv(in_sample_gammas_ref); gb = piv(in_sample_gammas).reindex(index=ga.index, columns=ga.columns)
            A_, B_ = ga.to_numpy(float), gb.to_numpy(float)   # the in-sample Gamma itself, up to sign and rotation, as for the refits
            if np.isnan(B_).any() or np.isnan(A_).any():
                failed.append("in-sample Gamma: values missing")
            else:
                U_, _s, Vt_ = np.linalg.svd(B_.T @ A_)
                dist_i = float(np.linalg.norm(B_ @ (U_ @ Vt_) - A_) / max(np.linalg.norm(A_), 1e-12))
                if not dist_i <= 1e-4:
                    failed.append(f"in-sample Gamma: Procrustes distance {dist_i:.2e} (allowed 1e-4)")
    # a fault in the reference is not the program's failure; the batch must stop on it
    outcome = "benchmark_fault" if any("BENCHMARK FAULT" in s for s in failed) else ("equivalent" if not failed else "ran_but_wrong")
    return {"outcome": outcome, "failed": failed, "structural": structural, "fitted_share_matching": share,
            "copied_share_matching": copied, "factors": fac, "in_sample_fitted_share_matching": share_i, "in_sample_gamma_distance": dist_i, "table3": t3, "table9": t9, "table4": t4, "expected_share_matching": share_e,
            "r2_difference": abs(r2_g - r2_o) if r2_g == r2_g else None, "rows_reference": len(oracle), "gamma": gam}


def _sharpe(x: np.ndarray) -> float:
    x = x[~np.isnan(x)]
    return float(x.mean() / x.std(ddof=0) * math.sqrt(12)) if len(x) > 2 else float("nan")   # sharpe.m line 31: divisor N


def _net_sharpe(net: np.ndarray, gross: np.ndarray) -> float:
    sys.path.insert(0, str(ROOT / "reference_pipeline"))
    from utils import annualised_net_sharpe
    ok = ~np.isnan(net) & ~np.isnan(gross)
    return float(annualised_net_sharpe(net[ok], gross[ok]))


def grade_l4(ours: pd.DataFrame, oracle: pd.DataFrame, smoothing: pd.DataFrame | None = None,
             smoothing_ref: pd.DataFrame | None = None) -> dict:
    """ours and oracle: the monthly frames (month, ls_gross, ls_net_19bp_scaled_weights, ls_turnover_raw_scaled_weights,
    tangency_gross), as the oracle's _monthly.csv."""
    o, g = oracle.copy(), ours.copy()
    for d in (o, g):
        d["month"] = pd.to_datetime(d["month"]) + pd.offsets.MonthEnd(0)
    structural = key_structure(g, o, ["month"], "monthly.csv")                     # structure first
    m = o.merge(g, on="month", how="left", suffixes=("_o", "_g"))
    failed, shares = list(structural), {}
    for c in L4_SERIES:
        if f"{c}_g" not in m:
            failed.append(f"series {c} missing"); structural.append(f"series {c} missing")   # an absent series is structural
            continue
        shares[c] = float(_match(m[f"{c}_g"].to_numpy(float), m[f"{c}_o"].to_numpy(float)).mean())
        if shares[c] < 1.0:
            failed.append(f"series {c}: {int(round((1 - shares[c]) * len(m)))} of {len(m)} months differ")
    checks = {}
    if "ls_gross_g" in m:
        checks["gross_sharpe"] = (_sharpe(m["ls_gross_g"].to_numpy(float)), _sharpe(m["ls_gross_o"].to_numpy(float)), SHARPE_TOL)
    if "ls_net_19bp_scaled_weights_g" in m and "ls_gross_g" in m:
        checks["net_sharpe"] = (_net_sharpe(m["ls_net_19bp_scaled_weights_g"].to_numpy(float), m["ls_gross_g"].to_numpy(float)),
                                _net_sharpe(m["ls_net_19bp_scaled_weights_o"].to_numpy(float), m["ls_gross_o"].to_numpy(float)),
                                SHARPE_TOL)
    if "tangency_net_19bp_scaled_weights_g" in m and "tangency_gross_g" in m:
        checks["tangency_net_sharpe_scaled_weights"] = (
            _net_sharpe(m["tangency_net_19bp_scaled_weights_g"].to_numpy(float), m["tangency_gross_g"].to_numpy(float)),
            _net_sharpe(m["tangency_net_19bp_scaled_weights_o"].to_numpy(float), m["tangency_gross_o"].to_numpy(float)),
            SHARPE_TOL)
    if "ls_turnover_raw_scaled_weights_g" in m:
        # every month that has a turnover (JF2_turnover_calcs.m lines 39 to 42): the first row is a real trade, the last is empty
        checks["mean_turnover"] = (float(np.nanmean(m["ls_turnover_raw_scaled_weights_g"].to_numpy(float))),
                                   float(np.nanmean(m["ls_turnover_raw_scaled_weights_o"].to_numpy(float))), TURNOVER_TOL)
    else:
        failed.append("series ls_turnover_raw_scaled_weights missing")
    for k, (ours_v, ora_v, tol) in checks.items():
        if not (abs(ours_v - ora_v) <= tol):
            failed.append(f"{k} differs by {abs(ours_v - ora_v):.4f} (allowed {tol})")
    if smoothing_ref is not None:                        # KPP Table VIII, each value within its tolerance
        need = {"portfolio", "gamma", "gross_sharpe", "net_sharpe", "turnover"}   # net_sharpe here is the net Sharpe on _scaled_weights (the headline)
        if smoothing is None or not need <= set(smoothing.columns):
            failed.append("smoothing.csv missing or without portfolio, gamma, gross_sharpe, net_sharpe, turnover")
        else:
            a = smoothing_ref.assign(gamma=smoothing_ref["gamma"].astype(float).round(2), portfolio=smoothing_ref["portfolio"].astype(str))
            b = smoothing.assign(gamma=pd.to_numeric(smoothing["gamma"], errors="coerce").round(2), portfolio=smoothing["portfolio"].astype(str))
            _st = key_structure(b, a, ["portfolio", "gamma"], "smoothing.csv")                   # structure first
            structural += _st; failed += _st
            mm = a.merge(b, on=["portfolio", "gamma"], how="left", suffixes=("_o", "_g"))
            for c, tol in (("gross_sharpe", SHARPE_TOL), ("net_sharpe", SHARPE_TOL), ("turnover", TURNOVER_TOL)):   # net_sharpe here is the net Sharpe on _scaled_weights (the headline)
                bad = int((~_match(pd.to_numeric(mm[f"{c}_g"], errors="coerce").to_numpy(float), mm[f"{c}_o"].to_numpy(float))).sum())   # the element rule
                if bad:
                    failed.append(f"smoothing grid {c}: {bad} of {len(mm)} values differ beyond the element rule")
    return {"outcome": "equivalent" if not failed else "ran_but_wrong", "failed": failed, "structural": structural,
            "months_reference": len(o), "share_by_series": shares}


def l5_statistics(monthly: pd.DataFrame, oos: pd.DataFrame | None) -> dict:
    """The chain's headline statistics, computed as the L4 grade computes them."""
    m = monthly.copy()
    g = lambda c: m[c].to_numpy(float) if c in m else np.full(len(m), np.nan)
    out = {"spread_gross_sharpe": _sharpe(g("ls_gross")),
           "spread_net_sharpe": _net_sharpe(g("ls_net_19bp_scaled_weights"), g("ls_gross")),   # the scaled_weights headline
           "tangency_gross_sharpe": _sharpe(g("tangency_gross")),
           "tangency_net_sharpe": _net_sharpe(g("tangency_net_19bp_scaled_weights"), g("tangency_gross")),
           "spread_mean_turnover_raw": float(np.nanmean(g("ls_turnover_raw_scaled_weights")))}
    if oos is not None and {"actual", "fitted"} <= set(oos.columns):
        a, f = oos["actual"].to_numpy(float), oos["fitted"].to_numpy(float)
        ok = ~np.isnan(a) & ~np.isnan(f)
        out["oos_r2"] = float(1 - ((a[ok] - f[ok]) ** 2).sum() / (a[ok] ** 2).sum())
    return out


def reference_sha256(oracle_monthly_csv: Path) -> str:
    """The identity of the reference an L5 band belongs to: the sha256 of the L4 target monthly.csv."""
    import hashlib
    return hashlib.sha256(Path(oracle_monthly_csv).read_bytes()).hexdigest()


def load_current_band(band_file: Path, oracle_monthly_csv: Path) -> tuple[dict | None, str]:
    """The L5 band only if it was built for the current reference (its reference_sha256 equals that of the L4 targets); else
    (None, the reason). A missing or stale band means the L5 benchmark is not ready, never an L4 grade presented as L5."""
    band_file = Path(band_file)
    if not band_file.exists():
        return None, f"no L5 band ({band_file.name}): the benchmark is not ready"
    import json
    band = json.loads(band_file.read_text())
    want = reference_sha256(oracle_monthly_csv)
    if band.get("reference_sha256") != want:
        return None, (f"the L5 band was built for another reference (its reference_sha256 {band.get('reference_sha256')!r}, the "
                      f"current L4 targets {want[:12]}...): the benchmark is not ready; rebuild the band")
    return band, ""


def grade_l5(ours: pd.DataFrame, oracle: pd.DataFrame, oos: pd.DataFrame | None = None, band: dict | None = None) -> dict:
    """L5: with a band, pass when every headline statistic lies in its band; the month-by-month L4 grade is reported
    beside it. Without a band, graded as L4."""
    month = grade_l4(ours, oracle)
    if band is None:
        return month
    if month.get("structural"):                      # keys, months and series before the band
        return {"outcome": "ran_but_wrong", "failed": list(month["structural"]), "statistics": None, "graded_on": "structure",
                "month_by_month": month}
    stats = l5_statistics(ours, oos)
    failed = []
    for k, b in band["band"].items():
        v = stats.get(k)
        if v is None or not (b["low"] <= v <= b["high"]):
            failed.append(f"{k} = {v} outside the band {b['low']:.6f} to {b['high']:.6f}")
    return {"outcome": "equivalent" if not failed else "ran_but_wrong", "failed": failed, "statistics": stats,
            "graded_on": "band", "month_by_month": month}
