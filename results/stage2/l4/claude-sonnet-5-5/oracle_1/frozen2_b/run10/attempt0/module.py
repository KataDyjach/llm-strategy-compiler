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
    preds = pd.read_parquet(f"{IN}/oos_predictions.parquet",
                            columns=["cusip", "date", "actual", "expected"])
    preds["m"] = mkey(preds["date"])
    preds = preds.drop_duplicates(["cusip", "m"])
    tf = pd.read_parquet(f"{IN}/train_factors.parquet")
    tf["m"] = mkey(tf["date"])
    gm = pd.read_parquet(f"{IN}/gammas.parquet")
    gm["m"] = pd.to_datetime(gm["refit_month"].astype(str)).dt.to_period("M")

    inst = [i for i in gm["instrument"].unique() if i != "const"]
    panel = pd.read_parquet(f"{IN}/prepared_panel.parquet", columns=["cusip", "date"] + inst)
    panel["m"] = mkey(panel["date"])
    panel = panel.drop(columns="date").drop_duplicates(["cusip", "m"])

    months = sorted(preds["m"].unique())
    fcols = ["f1", "f2", "f3", "f4", "f5"]

    spread_books, tang_books, rets, month_end = [], [], [], []
    for m in months:
        p = preds[preds["m"] == m]
        p = p[p["expected"].notna() & p["actual"].notna()]
        p = p.set_index("cusip")
        month_end.append(m.to_timestamp(how="end").normalize())
        r = p["actual"]
        rets.append(r)

        # ---- spread book
        e = p["expected"].values
        n = len(e)
        if n == 0:
            spread_books.append(None)
        else:
            se = np.sort(e)
            probs = (np.arange(1, n + 1) - 0.5) / n
            q80 = np.interp(0.8, probs, se)
            q20 = np.interp(0.2, probs, se)
            lg = e >= q80
            sh = e <= q20
            w = np.zeros(n)
            if lg.sum() > 0:
                w[lg] = 1.0 / lg.sum()
            if sh.sum() > 0:
                w[sh] -= 1.0 / sh.sum()
            spread_books.append(pd.Series(w, index=p.index))

        # ---- tangency book
        book = None
        t = tf[tf["m"] == m].sort_values("position")
        g = gm[gm["m"] == m]
        if len(t) >= 2 and len(g) > 0 and n > 0:
            X = t[fcols].values
            mu = X.mean(axis=0)
            Sig = np.cov(X, rowvar=False, ddof=1)
            q = None
            try:
                if np.linalg.matrix_rank(Sig) < Sig.shape[0]:
                    raise np.linalg.LinAlgError
                h = np.linalg.solve(Sig, mu)
            except np.linalg.LinAlgError:
                h = np.linalg.pinv(Sig) @ mu
            sh_ = h.sum()
            if np.isfinite(sh_) and sh_ != 0 and np.all(np.isfinite(h)):
                u = h / sh_
                if u @ mu < 0:
                    u = -u
                var = u @ Sig @ u
                if np.isfinite(var) and var > 0:
                    q = 0.01 * u / np.sqrt(var)
            if q is not None:
                G = g.pivot_table(index="instrument", columns="factor", values="gamma", aggfunc="first")
                G = G[sorted(G.columns)]
                pm = panel[panel["m"] == m].set_index("cusip")
                pm = pm.reindex(p.index)
                Z = pm[inst].fillna(0.0).values
                Zc = np.column_stack([Z, np.ones(len(Z))])
                Gm = G.reindex(inst + ["const"]).fillna(0.0).values
                D = Zc @ Gm
                A = D.T @ D
                try:
                    if np.linalg.matrix_rank(A) < A.shape[0]:
                        raise np.linalg.LinAlgError
                    H = np.linalg.solve(A, D.T)
                except np.linalg.LinAlgError:
                    H = np.linalg.pinv(A) @ D.T
                w = H.T @ q
                book = pd.Series(w, index=p.index)
        tang_books.append(book)

    def raw(u, v):
        idx = u.index.union(v.index)
        return np.abs(v.reindex(idx).fillna(0.0).values - u.reindex(idx).fillna(0.0).values).sum()

    def run(targets, g):
        smooth = []
        prev = None
        for tgt in targets:
            if tgt is None:
                s = None
            elif prev is None:
                s = tgt.copy()
            else:
                s = (1 - g) * tgt + g * prev.reindex(tgt.index).fillna(0.0)
            smooth.append(s)
            prev = s
        T = len(smooth)
        gross = np.full(T, np.nan)
        net = np.full(T, np.nan)
        rawt = np.full(T, np.nan)
        tov = []
        for t in range(T):
            s = smooth[t]
            if s is not None:
                gross[t] = float((s * rets[t].reindex(s.index)).sum())
            if t + 1 < T and s is not None and smooth[t + 1] is not None:
                rw = raw(s, smooth[t + 1])
                rawt[t] = rw
                net[t] = gross[t] - COST * rw
                den = np.abs(s.values).sum()
                if den > 0:
                    tov.append(rw / den)
        return gross, net, rawt, (np.mean(tov) if tov else np.nan)

    def sharpe(gross, net):
        gm_ = gross[np.isfinite(gross)]
        gs = np.nan
        if len(gm_) >= 2:
            sd = gm_.std(ddof=0)
            if np.isfinite(sd) and sd > 0:
                gs = np.sqrt(12) * gm_.mean() / sd
        ok = np.isfinite(gross) & np.isfinite(net)
        ns = np.nan
        if ok.sum() >= 2:
            sd = gross[ok].std(ddof=1)
            if np.isfinite(sd) and sd > 0:
                ns = np.sqrt(12) * net[ok].mean() / sd
        return gs, ns

    rows = []
    monthly = {}
    for name, books in (("spread", spread_books), ("tangency", tang_books)):
        for g in GAMMAS:
            gross, net, rawt, tov = run(books, g)
            gs, ns = sharpe(gross, net)
            rows.append({"portfolio": name, "gamma": g, "gross_sharpe": gs,
                         "net_sharpe": ns, "turnover": tov})
            if g == 0.0:
                monthly[name] = (gross, net, rawt)

    mo = pd.DataFrame({
        "month": [d.strftime("%Y-%m-%d") for d in month_end],
        "ls_gross": monthly["spread"][0],
        "ls_net_19bp_scaled_weights": monthly["spread"][1],
        "ls_turnover_raw_scaled_weights": monthly["spread"][2],
        "tangency_gross": monthly["tangency"][0],
        "tangency_net_19bp_scaled_weights": monthly["tangency"][1],
    })
    mo.to_csv(f"{OUT}/monthly.csv", index=False)
    pd.DataFrame(rows).to_csv(f"{OUT}/smoothing.csv", index=False)


if __name__ == "__main__":
    main()
