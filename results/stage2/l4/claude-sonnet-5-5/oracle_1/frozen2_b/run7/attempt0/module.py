import numpy as np
import pandas as pd
import os

IN = "/inputs/"
OUT = "/output/"
COST = 0.00189


def mkey(s):
    return pd.to_datetime(s).dt.to_period("M")


def tangency_q(F):
    F = np.asarray(F, float)
    T = F.shape[0]
    if T < 2:
        return None
    mu = F.mean(axis=0)
    X = F - mu
    S = X.T @ X / (T - 1)
    try:
        if np.linalg.matrix_rank(S) < S.shape[0]:
            h = np.linalg.pinv(S) @ mu
        else:
            h = np.linalg.solve(S, mu)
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


def sharpe(x, ddof_den_series, ddof, num=None):
    pass


def sharpe_gross(g):
    g = np.asarray(g, float)
    g = g[np.isfinite(g)]
    if len(g) < 2:
        return np.nan
    sd = g.std(ddof=0)
    if not np.isfinite(sd) or sd == 0:
        return np.nan
    return np.sqrt(12) * g.mean() / sd


def sharpe_net(g, n):
    g = np.asarray(g, float)
    n = np.asarray(n, float)
    m = np.isfinite(g) & np.isfinite(n)
    g = g[m]
    n = n[m]
    if len(g) < 2:
        return np.nan
    sd = g.std(ddof=1)
    if not np.isfinite(sd) or sd == 0:
        return np.nan
    return np.sqrt(12) * n.mean() / sd


def run_portfolio(months, targets, rets, gamma):
    """targets: dict month -> Series (index cusip) or None; rets: dict month -> Series."""
    T = len(months)
    gross = np.full(T, np.nan)
    raw = np.full(T, np.nan)
    rel = np.full(T, np.nan)
    books = [None] * T
    prev = None
    for i, m in enumerate(months):
        tg = targets[m]
        if tg is None:
            books[i] = None
            prev = None
            continue
        if prev is None:
            w = tg.copy()
        else:
            p = prev.reindex(tg.index).fillna(0.0)
            w = (1 - gamma) * tg + gamma * p
        books[i] = w
        r = rets[m].reindex(w.index)
        gross[i] = float(np.dot(w.values, r.values))
        prev = w
    for i in range(T - 1):
        u, v = books[i], books[i + 1]
        if u is None or v is None:
            continue
        idx = u.index.union(v.index)
        uu = u.reindex(idx).fillna(0.0).values
        vv = v.reindex(idx).fillna(0.0).values
        rw = np.abs(vv - uu).sum()
        raw[i] = rw
        den = np.abs(uu).sum()
        rel[i] = rw / den if den > 0 else np.nan
    net = gross - COST * raw
    return gross, net, raw, rel


def main():
    os.makedirs(OUT, exist_ok=True)
    gam = pd.read_parquet(IN + "gammas.parquet")
    gam["m"] = mkey(gam["refit_month"])
    chars = [c for c in gam["instrument"].unique() if c != "const"]

    oos = pd.read_parquet(IN + "oos_predictions.parquet",
                          columns=["cusip", "date", "actual", "expected"])
    oos["m"] = mkey(oos["date"])
    panel = pd.read_parquet(IN + "prepared_panel.parquet", columns=["cusip", "date"] + chars)
    panel["m"] = mkey(panel["date"])
    panel = panel.drop(columns=["date"])
    tf = pd.read_parquet(IN + "train_factors.parquet")
    tf["m"] = mkey(tf["date"])

    months = sorted(oos["m"].unique())
    fcols = ["f1", "f2", "f3", "f4", "f5"]

    gam_groups = {k: g for k, g in gam.groupby("m")}
    tf_groups = {k: g.sort_values("position") for k, g in tf.groupby("m")}
    pan_groups = {k: g for k, g in panel.groupby("m")}
    oos_groups = {k: g for k, g in oos.groupby("m")}

    spread_t, tang_t, rets = {}, {}, {}
    for m in months:
        o = oos_groups[m].drop_duplicates("cusip").set_index("cusip")
        r = o["actual"]
        rets[m] = r
        # spread
        e = o["expected"].dropna()
        n = len(e)
        tgt = pd.Series(0.0, index=o.index)
        if n > 0:
            es = np.sort(e.values)
            probs = (np.arange(1, n + 1) - 0.5) / n
            q80 = np.interp(0.8, probs, es)
            q20 = np.interp(0.2, probs, es)
            lo = e.index[(e.values >= q80)]
            sh = e.index[(e.values <= q20)]
            if len(lo) > 0 and len(sh) > 0:
                tgt.loc[lo] = 1.0 / len(lo)
                tgt.loc[sh] -= 1.0 / len(sh)
                spread_t[m] = tgt
            else:
                spread_t[m] = None
        else:
            spread_t[m] = None
        # tangency
        q = None
        if m in tf_groups:
            q = tangency_q(tf_groups[m][fcols].values)
        if q is None or m not in gam_groups or m not in pan_groups:
            tang_t[m] = None
            continue
        g = gam_groups[m]
        G = g.pivot(index="instrument", columns="factor", values="gamma")
        p = pan_groups[m].drop_duplicates("cusip").set_index("cusip").reindex(o.index)
        Z = p[chars].fillna(0.0).values
        Z = np.column_stack([Z, np.ones(len(Z))])
        order = chars + ["const"]
        Gm = G.reindex(order).values[:, :5]
        D = Z @ Gm
        A = D.T @ D
        try:
            if np.linalg.matrix_rank(A) < A.shape[0]:
                x = np.linalg.pinv(A) @ q
            else:
                x = np.linalg.solve(A, q)
        except np.linalg.LinAlgError:
            x = np.linalg.pinv(A) @ q
        w = D @ x
        tang_t[m] = pd.Series(w, index=o.index)

    gammas = [round(0.1 * k, 1) for k in range(10)]
    rows = []
    monthly = None
    for name, tg in (("spread", spread_t), ("tangency", tang_t)):
        for gm in gammas:
            gross, net, raw, rel = run_portfolio(months, tg, rets, gm)
            to = np.nanmean(rel) if np.isfinite(rel).any() else np.nan
            rows.append(dict(portfolio=name, gamma=gm,
                             gross_sharpe=sharpe_gross(gross),
                             net_sharpe=sharpe_net(gross, net),
                             turnover=to))
            if gm == 0.0:
                if name == "spread":
                    monthly = pd.DataFrame({
                        "month": [m.to_timestamp(how="end").normalize().strftime("%Y-%m-%d")
                                  for m in months],
                        "ls_gross": gross,
                        "ls_net_19bp_scaled_weights": net,
                        "ls_turnover_raw_scaled_weights": raw})
                else:
                    monthly["tangency_gross"] = gross
                    monthly["tangency_net_19bp_scaled_weights"] = net
    monthly.to_csv(OUT + "monthly.csv", index=False)
    pd.DataFrame(rows).to_csv(OUT + "smoothing.csv", index=False)


main()
