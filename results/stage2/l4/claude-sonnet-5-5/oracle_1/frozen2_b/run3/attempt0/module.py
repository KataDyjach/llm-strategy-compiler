import os
import numpy as np
import pandas as pd

IN = "/inputs"
OUT = "/output"
COST = 0.00189
GAMMAS = [round(0.1 * k, 1) for k in range(10)]


def mkey(s):
    return pd.to_datetime(s).dt.to_period("M")


def main():
    os.makedirs(OUT, exist_ok=True)
    oos = pd.read_parquet(f"{IN}/oos_predictions.parquet",
                          columns=["cusip", "date", "actual", "expected"])
    oos["m"] = mkey(oos["date"])
    oos = oos.dropna(subset=["expected"])
    fac = pd.read_parquet(f"{IN}/factors_oos.parquet", columns=["date"])
    months = sorted(set(mkey(fac["date"])))
    tr = pd.read_parquet(f"{IN}/train_factors.parquet")
    tr["m"] = mkey(tr["date"])
    gam = pd.read_parquet(f"{IN}/gammas.parquet")
    gam["m"] = mkey(gam["refit_month"])
    fcols = ["f1", "f2", "f3", "f4", "f5"]

    instr_all = sorted(gam["instrument"].unique())
    chars = [c for c in instr_all if c != "const"]
    panel = pd.read_parquet(f"{IN}/prepared_panel.parquet", columns=["cusip", "date"] + chars)
    panel["m"] = mkey(panel["date"])
    panel = panel.drop(columns=["date"])

    oos_g = {k: v for k, v in oos.groupby("m")}
    pan_g = {k: v for k, v in panel.groupby("m")}
    tr_g = {k: v for k, v in tr.groupby("m")}
    gam_g = {k: v for k, v in gam.groupby("m")}

    spread_t = {}   # month -> pd.Series target weights
    tang_t = {}
    rets = {}       # month -> pd.Series of actual by cusip (cross-section)

    for m in months:
        d = oos_g.get(m)
        if d is None or len(d) == 0:
            continue
        d = d.drop_duplicates("cusip").set_index("cusip")
        rets[m] = d["actual"]
        # spread
        e = d["expected"].values
        n = len(e)
        srt = np.sort(e)
        probs = (np.arange(1, n + 1) - 0.5) / n
        p20 = np.interp(0.2, probs, srt)
        p80 = np.interp(0.8, probs, srt)
        lg = e >= p80
        sh = e <= p20
        w = pd.Series(0.0, index=d.index)
        nl, ns = lg.sum(), sh.sum()
        if nl > 0 and ns > 0:
            w[lg] = 1.0 / nl
            w[sh] = -1.0 / ns
            spread_t[m] = w[w != 0]
        # tangency
        t = tr_g.get(m)
        q = None
        if t is not None and len(t) > 1:
            t = t.sort_values("position")
            F = t[fcols].values
            mu = F.mean(axis=0)
            S = np.cov(F, rowvar=False, ddof=1)
            try:
                if np.linalg.matrix_rank(S) < S.shape[0]:
                    raise np.linalg.LinAlgError
                h = np.linalg.solve(S, mu)
            except np.linalg.LinAlgError:
                h = np.linalg.pinv(S) @ mu
            sm = h.sum()
            if np.isfinite(sm) and sm != 0 and np.all(np.isfinite(h)):
                u = h / sm
                if u @ mu < 0:
                    u = -u
                var = u @ S @ u
                if np.isfinite(var) and var > 0:
                    q = 0.01 * u / np.sqrt(var)
        g = gam_g.get(m)
        z = pan_g.get(m)
        if q is not None and g is not None and z is not None:
            G = g.pivot(index="instrument", columns="factor", values="gamma")
            z = z.drop_duplicates("cusip").set_index("cusip")
            z = z.loc[z.index.intersection(d.index)]
            if len(z) > 0:
                Z = z[chars].fillna(0.0)
                Z = Z.copy()
                Z["const"] = 1.0
                ins = list(G.index)
                Zm = Z[ins].values
                D = Zm @ G.values
                A = D.T @ D
                try:
                    if np.linalg.matrix_rank(A) < A.shape[0]:
                        raise np.linalg.LinAlgError
                    wv = D @ np.linalg.solve(A, q)
                except np.linalg.LinAlgError:
                    wv = D @ (np.linalg.pinv(A) @ q)
                tang_t[m] = pd.Series(wv, index=Z.index)

    def run(targets, gamma):
        """returns gross (dict), raw, turnover ratio per month t (transition t->t+1)"""
        gross = {}
        raw = {}
        tov = {}
        prev = None
        prev_m = None
        books = {}
        for m in months:
            if m not in rets:
                prev = None
                continue
            tg = targets.get(m)
            if tg is None:
                gross[m] = np.nan
                books[m] = None
                prev = None
                continue
            cs = rets[m].index
            if prev is None:
                cur = tg.copy()
            else:
                pv = prev.reindex(cs).fillna(0.0)
                tgt = tg.reindex(cs).fillna(0.0)
                cur = (1 - gamma) * tgt + gamma * pv
                keep = tg.index.union(prev.index.intersection(cs))
                cur = cur.reindex(keep)
            cur = cur.fillna(0.0)
            r = rets[m].reindex(cur.index)
            gross[m] = float((cur * r).sum(skipna=False))
            books[m] = cur
            prev = cur
        # turnover
        ms = [m for m in months]
        for i in range(len(ms) - 1):
            u = books.get(ms[i])
            v = books.get(ms[i + 1])
            if u is None or v is None:
                continue
            idx = u.index.union(v.index)
            rw = float((v.reindex(idx).fillna(0.0) - u.reindex(idx).fillna(0.0)).abs().sum())
            raw[ms[i]] = rw
            den = float(u.abs().sum())
            if den > 0:
                tov[ms[i]] = rw / den
        return gross, raw, tov

    def sharpe(gross, raw, tov):
        gs = pd.Series({m: gross.get(m, np.nan) for m in months}, dtype=float)
        g = gs.dropna()
        if len(g) >= 2:
            sd0 = g.std(ddof=0)
            gsh = np.sqrt(12) * g.mean() / sd0 if np.isfinite(sd0) and sd0 > 0 else np.nan
        else:
            gsh = np.nan
        net = pd.Series({m: (gs[m] - COST * raw[m]) if m in raw and np.isfinite(gs[m]) else np.nan
                         for m in months}, dtype=float)
        ok = net.notna() & gs.notna()
        if ok.sum() >= 2:
            sd1 = gs[ok].std(ddof=1)
            nsh = np.sqrt(12) * net[ok].mean() / sd1 if np.isfinite(sd1) and sd1 > 0 else np.nan
        else:
            nsh = np.nan
        tv = np.mean(list(tov.values())) if tov else np.nan
        return gsh, nsh, tv, gs, net

    rows = []
    monthly = pd.DataFrame({"month": [m.to_timestamp(how="end").normalize() for m in months]})
    for name, targets in (("spread", spread_t), ("tangency", tang_t)):
        for gm in GAMMAS:
            gross, raw, tov = run(targets, gm)
            gsh, nsh, tv, gs, net = sharpe(gross, raw, tov)
            rows.append({"portfolio": name, "gamma": gm, "gross_sharpe": gsh,
                         "net_sharpe": nsh, "turnover": tv})
            if gm == 0.0:
                if name == "spread":
                    monthly["ls_gross"] = gs.values
                    monthly["ls_net_19bp_scaled_weights"] = net.values
                    monthly["ls_turnover_raw_scaled_weights"] = [raw.get(m, np.nan) for m in months]
                else:
                    monthly["tangency_gross"] = gs.values
                    monthly["tangency_net_19bp_scaled_weights"] = net.values
    monthly["month"] = monthly["month"].dt.strftime("%Y-%m-%d")
    monthly = monthly[["month", "ls_gross", "ls_net_19bp_scaled_weights",
                       "ls_turnover_raw_scaled_weights", "tangency_gross",
                       "tangency_net_19bp_scaled_weights"]]
    monthly.to_csv(f"{OUT}/monthly.csv", index=False, float_format="%.17g")
    pd.DataFrame(rows).to_csv(f"{OUT}/smoothing.csv", index=False, float_format="%.17g")


main()
