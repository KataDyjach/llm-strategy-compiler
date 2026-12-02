import numpy as np
import pandas as pd

IN = "/inputs/"
OUT = "/output/"
COST = 0.00189
GRID = [round(0.1 * k, 1) for k in range(10)]


def per(s):
    return pd.to_datetime(s).dt.to_period("M")


def tangency_q(F):
    F = np.asarray(F, dtype=float)
    T = F.shape[0]
    if T < 2 or not np.all(np.isfinite(F)):
        return None
    mu = F.mean(axis=0)
    X = F - mu
    S = X.T @ X / (T - 1)
    try:
        h = np.linalg.solve(S, mu)
        if not np.all(np.isfinite(h)):
            raise np.linalg.LinAlgError
    except np.linalg.LinAlgError:
        h = np.linalg.pinv(S) @ mu
    sh = h.sum()
    if (not np.isfinite(sh)) or sh == 0 or not np.all(np.isfinite(h)):
        return None
    u = h / sh
    if u @ mu < 0:
        u = -u
    var = u @ S @ u
    if (not np.isfinite(var)) or var <= 0:
        return None
    return 0.01 * u / np.sqrt(var)


def spread_target(cusips, expected):
    e = np.asarray(expected, dtype=float)
    ok = np.isfinite(e)
    w = pd.Series(0.0, index=cusips)
    if ok.sum() == 0:
        return w
    ev = np.sort(e[ok])
    n = len(ev)
    p = (np.arange(1, n + 1) - 0.5) / n
    q80 = np.interp(0.8, p, ev)
    q20 = np.interp(0.2, p, ev)
    long = ok & (e >= q80)
    short = ok & (e <= q20)
    vals = np.zeros(len(e))
    if long.sum() > 0:
        vals[long] = 1.0 / long.sum()
    if short.sum() > 0:
        vals[short] -= 1.0 / short.sum()
    w[:] = vals
    return w


def run_book(targets, rets, g):
    """targets: list of Series or None; rets: list of Series (actual by cusip)."""
    n = len(targets)
    gross = np.full(n, np.nan)
    raw = np.full(n, np.nan)
    tov = np.full(n, np.nan)
    prev = None
    books = [None] * n
    for t in range(n):
        tg = targets[t]
        if tg is None:
            prev = None
            continue
        if prev is None:
            w = tg.copy()
        else:
            w = (1 - g) * tg + g * prev.reindex(tg.index).fillna(0.0)
        books[t] = w
        gross[t] = (w * rets[t].reindex(w.index)).sum(skipna=True)
        prev = w
    for t in range(n - 1):
        u, v = books[t], books[t + 1]
        if u is None or v is None:
            continue
        idx = u.index.union(v.index)
        d = (v.reindex(idx).fillna(0.0) - u.reindex(idx).fillna(0.0)).abs().sum()
        raw[t] = d
        den = u.abs().sum()
        if den > 0:
            tov[t] = d / den
    return gross, raw, tov


def sharpes(gross, raw, tov):
    g = gross[np.isfinite(gross)]
    gs = np.nan
    if len(g) >= 2:
        sd = g.std(ddof=0)
        if np.isfinite(sd) and sd > 0:
            gs = np.sqrt(12) * g.mean() / sd
    net = gross - COST * raw
    m = np.isfinite(gross) & np.isfinite(net)
    ns = np.nan
    if m.sum() >= 2:
        sd = gross[m].std(ddof=1)
        if np.isfinite(sd) and sd > 0:
            ns = np.sqrt(12) * net[m].mean() / sd
    tv = np.nanmean(tov) if np.isfinite(tov).any() else np.nan
    return gs, ns, tv, net


def main():
    pred = pd.read_parquet(IN + "oos_predictions.parquet",
                           columns=["cusip", "date", "actual", "expected"])
    pred["m"] = per(pred["date"])
    panel_cols = pd.read_parquet(IN + "prepared_panel.parquet").columns.tolist() \
        if False else None
    gam = pd.read_parquet(IN + "gammas.parquet")
    gam["m"] = pd.to_datetime(gam["refit_month"]).dt.to_period("M")
    tr = pd.read_parquet(IN + "train_factors.parquet")
    tr["m"] = per(tr["date"])
    insts = [i for i in gam["instrument"].unique() if i != "const"]
    panel = pd.read_parquet(IN + "prepared_panel.parquet",
                            columns=["cusip", "date"] + insts)
    panel["m"] = per(panel["date"])
    panel = panel.drop(columns=["date"])

    months = sorted(pred["m"].unique())
    fcols = ["f1", "f2", "f3", "f4", "f5"]

    sp_t, tg_t, rets = [], [], []
    for m in months:
        cs = pred[pred["m"] == m].drop_duplicates("cusip")
        cs = cs.set_index("cusip")
        r = cs["actual"]
        rets.append(r)
        sp_t.append(spread_target(cs.index, cs["expected"].values))

        # tangency
        tfm = tr[tr["m"] == m].sort_values("position")
        q = tangency_q(tfm[fcols].values) if len(tfm) else None
        gm = gam[gam["m"] == m]
        pm = panel[panel["m"] == m].drop_duplicates("cusip").set_index("cusip")
        pm = pm.reindex(cs.index).dropna(how="all", subset=insts) if len(pm) else pm
        if q is None or len(gm) == 0 or len(pm) == 0:
            tg_t.append(None)
            continue
        G = gm.pivot(index="instrument", columns="factor", values="gamma")
        G = G.reindex(columns=sorted(G.columns))
        names = list(G.index)
        Z = np.column_stack([
            np.ones(len(pm)) if nm == "const" else pm[nm].fillna(0.0).values
            for nm in names])
        D = Z @ G.values
        A = D.T @ D
        try:
            x = np.linalg.solve(A, q)
            if not np.all(np.isfinite(x)):
                raise np.linalg.LinAlgError
        except np.linalg.LinAlgError:
            x = np.linalg.pinv(A) @ q
        w = D @ x  # = H' q
        tg_t.append(pd.Series(w, index=pm.index))

    rows = []
    monthly = None
    for g in GRID:
        for name, tg in (("spread", sp_t), ("tangency", tg_t)):
            gross, raw, tov = run_book(tg, rets, g)
            gs, ns, tv, net = sharpes(gross, raw, tov)
            rows.append(dict(portfolio=name, gamma=g, gross_sharpe=gs,
                             net_sharpe=ns, turnover=tv))
            if g == 0.0:
                if monthly is None:
                    monthly = pd.DataFrame({"month": [p.to_timestamp("M").strftime("%Y-%m-%d")
                                                      if False else (p.to_timestamp() + pd.offsets.MonthEnd(0)).strftime("%Y-%m-%d")
                                                      for p in months]})
                if name == "spread":
                    monthly["ls_gross"] = gross
                    monthly["ls_net_19bp_scaled_weights"] = net
                    monthly["ls_turnover_raw_scaled_weights"] = raw
                else:
                    monthly["tangency_gross"] = gross
                    monthly["tangency_net_19bp_scaled_weights"] = net

    import os
    os.makedirs(OUT, exist_ok=True)
    monthly.to_csv(OUT + "monthly.csv", index=False)
    pd.DataFrame(rows).to_csv(OUT + "smoothing.csv", index=False)


main()
