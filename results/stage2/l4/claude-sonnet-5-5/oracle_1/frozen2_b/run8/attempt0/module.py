import numpy as np
import pandas as pd

IN = "/inputs/"
OUT = "/output/"
COST = 0.00189
GRID = [round(0.1 * i, 1) for i in range(10)]


def month_key(s):
    return pd.to_datetime(s).dt.to_period("M")


def quintile_legs(exp):
    x = np.sort(exp)
    n = len(x)
    p = (np.arange(1, n + 1) - 0.5) / n
    hi = np.interp(0.8, p, x)
    lo = np.interp(0.2, p, x)
    return hi, lo


def tangency_q(F):
    T = F.shape[0]
    if T < 2:
        return None
    mu = F.mean(axis=0)
    X = F - mu
    S = X.T @ X / (T - 1)
    try:
        if np.linalg.cond(S) > 1e12:
            raise np.linalg.LinAlgError
        h = np.linalg.solve(S, mu)
    except np.linalg.LinAlgError:
        h = np.linalg.pinv(S) @ mu
    sh = h.sum()
    if not np.isfinite(sh) or sh == 0 or not np.all(np.isfinite(h)):
        return None
    u = h / sh
    if u @ mu < 0:
        u = -u
    var = u @ S @ u
    if not np.isfinite(var) or var <= 0:
        return None
    return 0.01 * u / np.sqrt(var)


def run_book(targets, rets, cross, gamma):
    """targets: list of Series or None; rets: list of Series (cross-section returns);
    cross: list of index (cross-section). Returns gross array, raw array, turn array, books."""
    n = len(targets)
    gross = np.full(n, np.nan)
    books = [None] * n
    prev = None
    for t in range(n):
        tg = targets[t]
        if tg is None:
            prev = None
            continue
        idx = cross[t]
        tgt = tg.reindex(idx).fillna(0.0)
        if prev is None:
            w = tgt
        else:
            w = (1 - gamma) * tgt + gamma * prev.reindex(idx).fillna(0.0)
        books[t] = w
        gross[t] = float((w * rets[t].reindex(idx)).sum())
        prev = w
    raw = np.full(n, np.nan)
    turn = np.full(n, np.nan)
    for t in range(n - 1):
        u, v = books[t], books[t + 1]
        if u is None or v is None:
            continue
        r = float(v.sub(u, fill_value=0.0).abs().sum())
        raw[t] = r
        den = float(u.abs().sum())
        if den > 0:
            turn[t] = r / den
    return gross, raw, turn


def sharpes(gross, raw):
    net = gross - COST * raw
    g = gross[np.isfinite(gross)]
    gs = np.nan
    if len(g) >= 2:
        sd0 = np.sqrt(np.mean((g - g.mean()) ** 2))
        if np.isfinite(sd0) and sd0 > 0:
            gs = np.sqrt(12) * g.mean() / sd0
    m = np.isfinite(net) & np.isfinite(gross)
    ns = np.nan
    if m.sum() >= 2:
        sd1 = np.std(gross[m], ddof=1)
        if np.isfinite(sd1) and sd1 > 0:
            ns = np.sqrt(12) * net[m].mean() / sd1
    return gs, ns, net


def main():
    pred = pd.read_parquet(IN + "oos_predictions.parquet",
                           columns=["cusip", "date", "actual", "expected"])
    pred["date"] = pd.to_datetime(pred["date"]).astype("datetime64[ns]")
    pred = pred[np.isfinite(pred["actual"])]
    tf = pd.read_parquet(IN + "train_factors.parquet")
    tf["date"] = pd.to_datetime(tf["date"]).astype("datetime64[ns]")
    gm = pd.read_parquet(IN + "gammas.parquet")
    gm["m"] = month_key(gm["refit_month"])

    instr_all = list(pd.unique(gm["instrument"]))
    chars = [c for c in instr_all if c.lower() != "const"]
    const_names = [c for c in instr_all if c.lower() == "const"]
    order = chars + const_names
    panel = pd.read_parquet(IN + "prepared_panel.parquet", columns=["cusip", "date"] + chars)
    panel["date"] = pd.to_datetime(panel["date"]).astype("datetime64[ns]")

    dates = sorted(pred["date"].unique())
    fcols = ["f1", "f2", "f3", "f4", "f5"]

    gm_groups = {m: g for m, g in gm.groupby("m")}
    pred_g = {d: g for d, g in pred.groupby("date")}
    panel_g = {d: g for d, g in panel.groupby("date")}
    tf_g = {d: g for d, g in tf.groupby("date")}

    sp_t, sp_r, sp_c = [], [], []
    tg_t, tg_r, tg_c = [], [], []
    for d in dates:
        p = pred_g[d]
        p = p[np.isfinite(p["expected"])]
        p = p.drop_duplicates("cusip").set_index("cusip")
        # spread
        r = p["actual"]
        hi, lo = quintile_legs(p["expected"].values)
        longs = p.index[p["expected"].values >= hi]
        shorts = p.index[p["expected"].values <= lo]
        w = pd.concat([pd.Series(1.0 / len(longs), index=longs),
                       pd.Series(-1.0 / len(shorts), index=shorts)])
        w = w.groupby(level=0).sum()
        sp_t.append(w)
        sp_r.append(r)
        sp_c.append(p.index)

        # tangency
        pn = pred_g[d].drop_duplicates("cusip").set_index("cusip")
        pz = panel_g.get(d)
        q = None
        tw = None
        cs = pn.index
        rr = pn["actual"]
        if pz is not None:
            pz = pz.drop_duplicates("cusip").set_index("cusip")
            cs = pn.index.intersection(pz.index)
            rr = pn["actual"].reindex(cs)
            Z = pz.reindex(cs)[chars].fillna(0.0)
            Z = Z.assign(**{c: 1.0 for c in const_names}) if const_names else Z
            Zm = Z[order].values
            key = pd.Period(pd.Timestamp(d), "M")
            g = gm_groups.get(key)
            tr = tf_g.get(d)
            if g is not None and tr is not None:
                G = g.pivot(index="instrument", columns="factor", values="gamma").reindex(order)
                G = G[sorted(G.columns)].values
                F = tr.sort_values("position")[fcols].values
                q = tangency_q(F)
                if q is not None:
                    D = Zm @ G
                    A = D.T @ D
                    try:
                        if np.linalg.cond(A) > 1e12:
                            raise np.linalg.LinAlgError
                        H = np.linalg.solve(A, D.T)
                    except np.linalg.LinAlgError:
                        H = np.linalg.pinv(A) @ D.T
                    wv = H.T @ q
                    if np.all(np.isfinite(wv)):
                        tw = pd.Series(wv, index=cs)
        tg_t.append(tw)
        tg_r.append(rr)
        tg_c.append(cs)

    rows = []
    monthly = None
    for pf, (T, R, C) in {"spread": (sp_t, sp_r, sp_c), "tangency": (tg_t, tg_r, tg_c)}.items():
        for gma in GRID:
            gross, raw, turn = run_book(T, R, C, gma)
            gs, ns, net = sharpes(gross, raw)
            tv = np.nanmean(turn) if np.isfinite(turn).any() else np.nan
            rows.append(dict(portfolio=pf, gamma=gma, gross_sharpe=gs,
                             net_sharpe=ns, turnover=tv))
            if gma == 0.0:
                if monthly is None:
                    monthly = pd.DataFrame({"month": [pd.Timestamp(d).strftime("%Y-%m-%d") for d in dates]})
                if pf == "spread":
                    monthly["ls_gross"] = gross
                    monthly["ls_net_19bp_scaled_weights"] = net
                    monthly["ls_turnover_raw_scaled_weights"] = raw
                else:
                    monthly["tangency_gross"] = gross
                    monthly["tangency_net_19bp_scaled_weights"] = net
    monthly = monthly[["month", "ls_gross", "ls_net_19bp_scaled_weights",
                       "ls_turnover_raw_scaled_weights", "tangency_gross",
                       "tangency_net_19bp_scaled_weights"]]
    monthly.to_csv(OUT + "monthly.csv", index=False)
    pd.DataFrame(rows).to_csv(OUT + "smoothing.csv", index=False)


main()
