"""Validation of the evaluator against the fixed reference and the 160-configuration investigator experiment (protocol
page 14). Reads search months only. Tolerances are fixed below, before any comparison is made.

    python -m llm_pipeline.stage3_search.evaluator.validate_reference [cache_dir] [out_dir]

Writes <out_dir>/validation_reference.json and stops with a non-zero exit code if any check fails."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C, data, interface, model, portfolio as P

# ---- tolerances, fixed before comparison
TOL = {
    "gamma_vs_archived_refits": 1e-9,        # largest absolute difference of any Gamma or factor-history entry, K = 1..8
    "monthly_vs_reference_csv": 5.1e-9,      # the reference CSV is rounded to 8 decimals (half a unit = 5e-9) plus 1e-10
    "monthly_vs_pilot_csv": 1e-9,            # the experiment's monthly.csv holds unrounded values
    "sharpe_vs_pilot_scores": 1e-7,
    "sharpe_vs_protocol_4dp": 5e-5,          # protocol page 14 prints four decimals
    "tangency_direct_vs_reference_rule": 1e-12,
    "divisor_vs_stored": 1e-12,              # relative
    "rank_vs_stored": 0.0,
    "turnover_vs_pilot": 1e-9,               # normalised turnover against trade / exposure of the experiment's own monthly file
    "holdings_vs_independent": 1e-9,         # signed dollar holding of every bond-month against the independent rebuild
}
PROTOCOL_P14 = {"spread": {"scaled_gross_sd": 1.0965, "dollar_gross_sd": 0.6223, "dollar_net_sd": 0.6247},
                "tangency": {"scaled_gross_sd": 1.4965, "dollar_gross_sd": 0.5780, "dollar_net_sd": 0.5684}}
PILOT = "output/analysis/stage3_dollar_pilot_20261120"
ARCHIVE = "output/analysis/als_repeat_20261120"


def read_reference_months(path, last_month: str) -> pd.DataFrame:
    """The monthly reference file up to last_month ('YYYY-MM') and nothing after it. Lines are taken in order; of each line
    only the first seven characters (its month) are looked at before deciding; reading stops at the first later month, and
    no later value is parsed. The file must start with the column 'month' and be in date order."""
    import io
    kept = []
    with open(path, newline="") as f:
        header = f.readline()
        if not header.startswith("month,"):
            raise ValueError("the monthly reference file must start with the column 'month'")
        import re
        for line in f:
            if not re.fullmatch(r"\d{4}-\d{2}", line[:7]):      # a month this reader cannot recognise: stop without parsing anything
                raise ValueError("the monthly reference file has a line that does not start with a plain YYYY-MM month")
            if line[:7] > last_month:
                break
            kept.append(line)
    months = [l[:7] for l in kept]
    if months != sorted(months) or len(set(months)) != len(months):
        raise ValueError("the monthly reference file is not in date order")
    return pd.read_csv(io.StringIO(header + "".join(kept)), parse_dates=["month"])


def ref_config(strategy, k, smoothing):
    c = {"factors": k, "return_scaling": "duration_spread", "characteristics": "cross_sectional_rank", "fit_history": "expanding",
         "pricing_alpha": "restricted", "factor_mean": "full", "smoothing": smoothing}
    if strategy == "spread":
        c.update(entry_fraction="one_fifth", leg_weights="equal", retention_buffer=0)
    else:
        c.update(covariance_history="full", covariance_estimator="sample")
    return c


def main(cache_dir, out_dir):
    root = C.ROOT
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    checks, t_start = [], time.time()

    def check(name, value, limit, ok=None, **extra):
        passed = bool(value <= limit) if ok is None else bool(ok)
        checks.append({"check": name, "value": value, "limit": limit, "passed": passed, **extra})
        print(("PASS  " if passed else "FAIL  ") + f"{name}: {value!r} (limit {limit!r})", flush=True)

    # A. baseline fingerprints (handoff item 1)
    for f, want in C.REFERENCE_SHA256.items():
        check(f"sha256 {f}", 0 if C.sha256_file(root / f) == want else 1, 0)

    # B. the panel
    ev = interface.BondEvaluator(cache_dir, root=root)
    p, cal = ev.panel, ev.calendar
    check("panel months", abs(p.T - 125), 0, first=str(p.months[0]), last=str(p.months[-1]), rows=int(len(p.r_exc)), bonds=int(len(p.bonds)))
    worst = max(float(np.abs(data.rank_scale(p.raw[p.rows(t)]) - p.ranked[p.rows(t)]).max()) for t in range(p.T))
    check("rank of the unranked file equals the ranked file (same rows)", worst, TOL["rank_vs_stored"])
    j = {n: i for i, n in enumerate(p.chars)}
    rebuilt = np.maximum(C.DTS_FACTOR * p.raw[:, j["spread_dur"]] * p.raw[:, j["oas"]], C.DTS_FLOOR)
    check("duration-spread divisor rebuilt from raw values", float(np.max(np.abs(rebuilt / p.den_dts - 1))), TOL["divisor_vs_stored"])
    z = p.instruments("clipped_z_score")
    check("clipped z-scores finite, constant one", 0 if (np.isfinite(z).all() and (z[:, -1] == 1).all()) else 1, 0,
          zero_dispersion_columns=int(sum((z[p.rows(t), :-1].std(axis=0) == 0).sum() for t in range(p.T))),
          largest_abs_z=float(np.abs(z[:, :-1]).max()))

    # C. fits against the archived refits of the reference, K = 1..8 (89 refits each, development months only)
    inst = p.chars + ["const"]
    for k in range(1, 9):
        stem = "reference_run_full_winfac" + ("" if k == 5 else f"_k{k}")
        d = root / ARCHIVE / f"k{k:02d}"
        g = pd.read_parquet(d / f"{stem}_oos_gammas.parquet", filters=[("refit_month", "<=", C.SEARCH_LAST_MONTH)])
        h = pd.read_parquet(d / f"{stem}_oos_train_factors.parquet", filters=[("date", "<=", C.SEARCH_LAST_MONTH)])
        fits = ev.fits(model.ModelPath.of(ref_config("spread", k, 0.0)))
        dg = df = 0.0
        for t, f in fits.items():
            m = str(p.months[t])
            G = g[g.refit_month == m].pivot(index="instrument", columns="factor", values="gamma").loc[inst].to_numpy()
            F = h[h.date == m].sort_values("position")[[f"f{i}" for i in range(1, k + 1)]].to_numpy().T
            dg = max(dg, float(np.abs(G - f.gamma).max())); df = max(df, float(np.abs(F - f.factors).max()))
        its = [f.iterations for f in fits.values()]
        check(f"K={k} Gamma and factor history vs archived refits", max(dg, df), TOL["gamma_vs_archived_refits"], refits=len(fits),
              gamma=dg, factors=df, iterations_first=its[0], iterations_later_mean=float(np.mean(its[1:])), iterations_max=int(max(its)))

    # D. the unsmoothed restricted K=5 reference series and the three scores of protocol page 14
    ref = read_reference_months(root / C.REFERENCE_MONTHLY, C.SEARCH_LAST_MONTH)
    ref["per"] = ref["month"].dt.to_period("M"); ref = ref.set_index("per")
    check("reference monthly file: no month after the search period was read", int((ref.index > pd.Period(C.SEARCH_LAST_MONTH, freq="M")).sum()), 0,
          months_read=int(len(ref)), last_month_read=str(ref.index.max()))
    cols = {"spread": ("ls_gross", "ls_net_19bp", "ls_net_19bp_scaled_weights"),
            "tangency": ("tangency_gross", "tangency_net_19bp", "tangency_net_19bp_scaled_weights")}
    reference_scores = {}
    for strategy in ("spread", "tangency"):
        cfg = ref_config(strategy, 5, 0.0)
        acc = ev.series(strategy, cfg)
        r = ref.loc[p.months[acc.t]]
        sel = P.scored(acc, cal)
        for label, mine, col in (("gross", acc.gross, cols[strategy][0]), ("net, dollar cost", acc.net, cols[strategy][1]),
                                 ("net, scaled-weight cost", acc.net_scaled_cost, cols[strategy][2])):
            check(f"{strategy} K=5 monthly {label} vs reference CSV, 76 search months", float(np.abs(mine - r[col].to_numpy())[sel].max()),
                  TOL["monthly_vs_reference_csv"], all_88_months=float(np.abs(mine - r[col].to_numpy()).max()))
        s = {"dollar_net_sd": P.sharpe(acc.net[sel]), "dollar_gross_sd": P.sharpe(acc.net[sel], acc.gross[sel]),
             "scaled_gross_sd": P.sharpe(acc.net_scaled_cost[sel], acc.gross[sel])}
        reference_scores[strategy] = s
        for name, v in s.items():
            check(f"{strategy} K=5 {name} vs protocol page 14", abs(v - PROTOCOL_P14[strategy][name]), TOL["sharpe_vs_protocol_4dp"],
                  value_full=v, printed=PROTOCOL_P14[strategy][name])
        public, err = ev(strategy, cfg)
        check(f"{strategy} K=5 public score equals the rounded unrounded score", abs(public - P.millionths(s["dollar_net_sd"])), 0, millionths=public)

    # E. the 160-configuration experiment: K = 1..8, ten smoothing values, two portfolios
    pm = pd.read_csv(root / PILOT / "monthly.csv", parse_dates=["month"]); pm["per"] = pm["month"].dt.to_period("M")
    ps = pd.read_csv(root / PILOT / "scores.csv")
    worst = {"gross": 0.0, "net": 0.0, "dollar_trade": 0.0, "gross_dollar_exposure": 0.0}
    worst_turnover, undefined_turnover = 0.0, 0
    worst_sharpe, n, public_equal, table = 0.0, 0, 0, []
    for k in range(1, 9):
        for strategy in ("spread", "tangency"):
            for tick in range(10):
                g = tick / 10
                cfg = ref_config(strategy, k, g)
                score, err = ev(strategy, cfg)
                rec = ev.private_record(strategy, cfg)
                acc = ev.series(strategy, cfg)
                sel = P.scored(acc, cal)
                q = pm[(pm.k == k) & (pm.strategy == strategy) & np.isclose(pm.smoothing, g)].set_index("per").loc[p.months[acc.t[sel]]]
                assert len(q) == 76
                for name, mine in (("gross", acc.gross), ("net", acc.net), ("dollar_trade", acc.trade), ("gross_dollar_exposure", acc.exposure)):
                    worst[name] = max(worst[name], float(np.abs(mine[sel] - q[name].to_numpy()).max()))
                indep = (q["dollar_trade"] / q["gross_dollar_exposure"]).to_numpy()       # the experiment's own series
                worst_turnover = max(worst_turnover, float(np.nanmax(np.abs(acc.turnover[sel] - indep))))
                undefined_turnover += int(np.isnan(acc.turnover[sel]).sum())
                stored = rec["private"]["series"]["turnover"]
                assert [None if np.isnan(x) else float(x) for x in acc.turnover] == stored
                want = float(ps[(ps.k == k) & (ps.strategy == strategy) & np.isclose(ps.smoothing, g)].net_sharpe.iloc[0])
                worst_sharpe = max(worst_sharpe, abs(float(rec["score_repr"]) - want))
                public_equal += int(score == P.millionths(want)); n += 1
                table.append({"k": k, "strategy": strategy, "smoothing": g, "score_millionths": score, "pilot_net_sharpe": want})
    for name, v in worst.items():
        check(f"pilot monthly {name}, {n} configurations x 76 months", v, TOL["monthly_vs_pilot_csv"])
    check(f"pilot normalised turnover, {n} configurations x 76 months", worst_turnover, TOL["turnover_vs_pilot"], undefined_months=undefined_turnover)
    check("pilot net Sharpe", worst_sharpe, TOL["sharpe_vs_pilot_scores"], configurations=n)
    check("pilot: six-decimal scores equal", n - public_equal, 0, configurations=n)
    best = {s: max((r for r in table if r["k"] == 5 and r["strategy"] == s), key=lambda r: (r["score_millionths"], -r["smoothing"])) for s in ("spread", "tangency")}
    check("smoothing-only K=5 comparator: spread best at 0.0 with 0.6247, tangency best at 0.7 with 0.9911 (page 17)",
          0 if (best["spread"]["smoothing"] == 0.0 and best["tangency"]["smoothing"] == 0.7
                and abs(best["tangency"]["score_millionths"] / 1e6 - 0.9911) < 5e-5) else 1, 0, best=best)

    # F. direct volatility scaling against the reference normalisation, K=5, every search-period book month (page 5)
    fits = ev.fits(model.ModelPath.of(ref_config("tangency", 5, 0.0)))
    worst_w, sign_mismatch = 0.0, 0
    for t, f in fits.items():
        m, S = P.selected_mean(f.payoffs, "full"), P.sample_covariance(f.payoffs)
        v, _ = P.tangency_factor_weights(m, S)
        w = np.linalg.solve(S, m); tw = w / w.sum()
        if tw @ m < 0:
            tw = -tw
        tw = tw * (C.TARGET_VOL / np.sqrt(tw @ S @ tw))
        worst_w = max(worst_w, float(np.abs(v - tw).max())); sign_mismatch += int(np.sign(v[0]) != np.sign(tw[0]))
    check("tangency factor weights: direct scaling vs reference normalisation, K=5", worst_w, TOL["tangency_direct_vs_reference_rule"],
          months=len(fits), sign_mismatches=sign_mismatch)

    # G. fresh against cached: a second evaluator object on the same cache, and a third on an empty cache for three settings
    ev2 = interface.BondEvaluator(cache_dir, root=root, panel=p)
    same = sum(int(ev2(r["strategy"], ref_config(r["strategy"], r["k"], r["smoothing"])) == (r["score_millionths"], None)) for r in table)
    check("cached scores identical to fresh scores (160 configurations)", len(table) - same, 0, cache_hits=ev2.stats["cache_hits"], fresh=ev2.stats["fresh"])
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        ev3 = interface.BondEvaluator(tmp, root=root, panel=p)
        trio = [r for r in table if r["k"] == 3 and r["smoothing"] in (0.0, 0.7)]
        same = sum(int(ev3(r["strategy"], ref_config(r["strategy"], r["k"], r["smoothing"])) == (r["score_millionths"], None)) for r in trio)
        check("scores recomputed on an empty cache identical (K=3, four configurations)", len(trio) - same, 0, fits_computed=ev3.stats["fits_computed"])

    # H. page 4 local sensitivity (private): dollar-first against scaled-first smoothing, fixed K=5 settings, ten values
    order = []
    for strategy in ("spread", "tangency"):
        for tick in range(10):
            cfg = ref_config(strategy, 5, tick / 10)
            a, b = ev.series(strategy, cfg), ev.series(strategy, cfg, order="scaled_first")
            sel = P.scored(a, cal)
            order.append({"strategy": strategy, "smoothing": tick / 10, "dollar_first": P.sharpe(a.net[sel]), "scaled_first": P.sharpe(b.net[sel]),
                          "mean_trade_dollar_first": float(a.trade[sel].mean()), "mean_trade_scaled_first": float(b.trade[sel].mean())})
    z0 = [o for o in order if o["smoothing"] == 0.0]
    check("both smoothing orders agree at zero smoothing", max(abs(o["dollar_first"] - o["scaled_first"]) for o in z0), 1e-12)

    # I. signed holdings by bond and month, K=5, both portfolios, smoothing 0 and 0.7, against an independent rebuild.
    #    The rebuild uses the ARCHIVED reference fits (expected returns, Gamma, factor histories), the reference's own leg and
    #    tangency functions (reference_pipeline/utils.py at its pinned fingerprint) and pandas alignment by CUSIP. It shares
    #    no fit and no portfolio code with the evaluator.
    import importlib.util
    spec = importlib.util.spec_from_file_location("_ref_utils_validation", root / "reference_pipeline" / "utils.py")
    U = importlib.util.module_from_spec(spec); spec.loader.exec_module(U)
    d5 = root / ARCHIVE / "k05"
    end = pd.Timestamp(p.months[-1].to_timestamp(how="end").normalize())
    pred = pd.read_parquet(d5 / "reference_run_full_winfac_oos_predictions.parquet", columns=["date", "cusip", "expected", "scale_den"],
                           filters=[("date", "<=", end)])
    g5 = pd.read_parquet(d5 / "reference_run_full_winfac_oos_gammas.parquet", filters=[("refit_month", "<=", C.SEARCH_LAST_MONTH)])
    h5 = pd.read_parquet(d5 / "reference_run_full_winfac_oos_train_factors.parquet", filters=[("date", "<=", C.SEARCH_LAST_MONTH)])
    zz = pd.read_parquet(root / C.PANEL_RANKED, columns=["date", "cusip"] + p.chars, filters=[("date", "<=", end)])
    zz["const"] = 1.0
    indep = {"spread": [], "tangency": []}
    for date, grp in pred.groupby("date", sort=True):
        m = str(pd.Period(date, freq="M"))
        grp = grp.set_index("cusip")
        short, long_ = U.quintile_leg_masks(grp["expected"].to_numpy())
        indep["spread"].append((m, pd.Series((long_ / long_.sum() - short / short.sum()) / grp["scale_den"].to_numpy(), index=grp.index)))
        G = g5[g5.refit_month == m].pivot(index="instrument", columns="factor", values="gamma").loc[inst].to_numpy()
        F = h5[h5.date == m].sort_values("position")[[f"f{i}" for i in range(1, 6)]].to_numpy().T
        Zm = zz[zz["date"] == date].set_index("cusip").loc[grp.index, inst].to_numpy()
        Bm = Zm @ G
        w = np.linalg.solve(Bm.T @ Bm, Bm.T).T @ U.tangency_weights(F.mean(axis=1), np.cov(F))
        indep["tangency"].append((m, pd.Series(w / grp["scale_den"].to_numpy(), index=grp.index)))
    holdings_table = []
    for strategy in ("spread", "tangency"):
        for g in (0.0, 0.7):
            prev, worst_h, pairs, nonzero_mismatch = None, 0.0, 0, 0
            _, held = ev.series(strategy, ref_config(strategy, 5, g), keep_holdings=True)
            assert len(held) == len(indep[strategy]) == 89
            for (m, target), (t, bond, h) in zip(indep[strategy], held):
                assert m == str(p.months[t])
                cur = target if prev is None else g * prev.reindex(target.index).fillna(0.0) + (1.0 - g) * target
                mine = pd.Series(h, index=p.bonds[bond])
                assert set(mine.index) == set(cur.index)
                diff = (mine - cur.reindex(mine.index)).abs()
                worst_h = max(worst_h, float(diff.max())); pairs += len(diff)
                nonzero_mismatch += int(((mine != 0) != (cur.reindex(mine.index) != 0)).sum())
                prev = cur
            check(f"{strategy} K=5 smoothing {g}: signed holdings by CUSIP and month vs independent rebuild", worst_h, TOL["holdings_vs_independent"],
                  bond_months=pairs, months=89, positions_held_by_one_side_only=nonzero_mismatch)
            holdings_table.append({"strategy": strategy, "smoothing": g, "bond_months": pairs, "largest_abs_difference": worst_h})

    out = {"evaluator_version": ev.version, "fingerprints": ev.fingerprints, "inputs": p.fingerprint, "tolerances": TOL,
           "checks": checks, "all_passed": all(c["passed"] for c in checks), "reference_scores_private": reference_scores,
           "pilot_table_private": table, "smoothing_order_sensitivity_private": order, "holdings_reconciliation": holdings_table, "seconds": round(time.time() - t_start, 1),
           "stats": ev.stats}
    (out_dir / "validation_reference.json").write_text(json.dumps(out, indent=1))
    print(f"{sum(c['passed'] for c in checks)} of {len(checks)} checks passed; written {out_dir / 'validation_reference.json'}")
    return 0 if out["all_passed"] else 1


if __name__ == "__main__":
    date = time.strftime("%Y-%m-%d")
    cache = sys.argv[1] if len(sys.argv) > 1 else str(C.ROOT / f"data/_build/stage3_evaluator_{date}")
    outd = sys.argv[2] if len(sys.argv) > 2 else str(C.ROOT / f"results/stage3/evaluator_{date}")
    sys.exit(main(cache, outd))
