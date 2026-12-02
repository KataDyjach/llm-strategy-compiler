import os
import numpy as np
import pandas as pd

IN = "/inputs"
OUT = "/output"
COST = 0.00189
GAMMAS = [round(0.1 * k, 1) for k in range(10)]
CHARS = ["age", "coupon", "fce_val", "bp", "dte", "mom6_eq", "ep", "mcap", "eq_vol",
         "firm_debt", "mom6_m", "mom6_ind", "mom6_rat", "bk_lev", "mkt_lev", "turn_vol",
         "op_lev", "prof", "prof_chg", "rating", "d2d", "bond_skew_m", "mom6_spread",
         "spread_to_d2d", "bond_vol_m", "var_m", "vix_beta", "oas", "spread_dur"]


def to_month(s):
    return pd.to_datetime(s).astype("datetime64[ns]").dt.to_period("M")


def custom_quantile_thresholds(x, ps):
    xs = np.sort(x)
    n = len(xs)
    probs = (np.arange(1, n + 1) - 0.5) / n
    return [float(np.interp(p, probs, xs)) for p in ps]


def tangency_q(F):
    mu = F.mean(axis=0)
    T = F.shape[0]
    if T < 2:
        return None
    X = F - mu
    S = X.T @ X / (T - 1)
    try:
        h = np.linalg.solve(S, mu)
        if not np.all(np.isfinite(h)):
            h = np.linalg.pinv(S) @ mu
    except np.linalg.LinAlgError:
        h = np.linalg.pinv(S) @ mu
    sh = h.sum()
    if (not np.isfinite(sh)) or sh == 0:
        return None
    u = h / sh
    if u @ mu < 0:
        u = -u
    var = u @ S @ u
    if (not np.isfinite(var)) or var <= 0:
        return None
    return 0.01 * u / np.sqrt(var)


def smooth_run(targets, rets, gamma):
    """targets/rets: lists of Series (index cusip) or None. Returns gross list, books list."""
    gross, books = [], []
    prev = None
    for tgt, r in zip(targets, rets):
        if tgt is None:
            gross.append(np.nan)
            books.append(None)
            prev = None
            continue
        if prev is None:
            w = tgt.copy()
        else:
            p = prev.reindex(tgt.index).fillna(0.0)
            w = (1.0 - gamma) * tgt + gamma * p
        books.append(w)
        gross.append(float((w * r.reindex(w.index)).sum()))
        prev = w
    return np.array(gross), books


def raw_turn(u, v):
    idx = u.index.union(v.index)
    return float(np.abs(v.reindex(idx, fill_value=0.0).values - u.reindex(idx, fill_value=0.0).values).sum())


def evaluate(gross, books):
    T = len(gross)
    net = np.full(T, np.nan)
    raw = np.full(T, np.nan)
    tov = []
    for t in range(T - 1):
        u, v = books[t], books[t + 1]
        if u is None or v is None:
            continue
        rw = raw_turn(u, v)
        raw[t] = rw
        den = float(np.abs(u.values).sum())
        if den > 0:
            tov.append(rw / den)
        net[t] = gross[t] - COST * rw
    g = gross[np.isfinite(gross)]
    if len(g) >= 2 and np.std(g) > 0 and np.isfinite(np.std(g)):
        gs = np.sqrt(12) * g.mean() / np.std(g)
    else:
        gs = np.nan
    m = np.isfinite(net) & np.isfinite(gross)
    if m.sum() >= 2:
        sd1 = np.std(gross[m], ddof=1)
        ns = np.sqrt(12) * net[m].mean() / sd1 if (sd1 > 0 and np.isfinite(sd1)) else np.nan
    else:
        ns = np.nan
    turnover = float(np.mean(tov)) if tov else np.nan
    return net, raw, gs, ns, turnover


def main():
    os.makedirs(OUT, exist_ok=True)
    oos = pd.read_parquet(f"{IN}/oos_predictions.parquet", columns=["cusip", "date", "actual", "expected"])
    oos["m"] = to_month(oos["date"])
    panel = pd.read_parquet(f"{IN}/prepared_panel.parquet", columns=["cusip", "date", "r_dts"] + CHARS)
    panel["m"] = to_month(panel["date"])
    tf = pd.read_parquet(f"{IN}/train_factors.parquet")
    tf["m"] = to_month(tf["date"])
    gm = pd.read_parquet(f"{IN}/gammas.parquet")
    gm["m"] = pd.to_datetime(gm["refit_month"].astype(str)).dt.to_period("M")
    gm["inst"] = gm["instrument"].astype(str).str.strip().str.lower()

    months = sorted(oos["m"].unique())
    fcols = ["f1", "f2", "f3", "f4", "f5"]
    inst_order = [c.lower() for c in CHARS] + ["const"]

    oos_g = {m: g for m, g in oos.groupby("m")}
    pan_g = {m: g for m, g in panel.groupby("m")}
    tf_g = {m: g for m, g in tf.groupby("m")}
    gm_g = {m: g for m, g in gm.groupby("m")}

    sp_t, sp_r, tg_t, tg_r = [], [], [], []
    for m in months:
        # ---- spread
        g = oos_g[m]
        g = g[np.isfinite(g["expected"]) & np.isfinite(g["actual"])]
        g = g.drop_duplicates("cusip")
        if len(g) == 0:
            sp_t.append(None); sp_r.append(None)
        else:
            e = g["expected"].values
            p20, p80 = custom_quantile_thresholds(e, [0.2, 0.8])
            lng = e >= p80
            sht = e <= p20
            w = np.zeros(len(g))
            if lng.sum() > 0:
                w[lng] = 1.0 / lng.sum()
            if sht.sum() > 0:
                w[sht] = -1.0 / sht.sum()
            idx = pd.Index(g["cusip"].values)
            sp_t.append(pd.Series(w, index=idx))
            sp_r.append(pd.Series(g["actual"].values, index=idx))

        # ---- tangency
        ok = m in tf_g and m in gm_g and m in pan_g
        if not ok:
            tg_t.append(None); tg_r.append(None)
            continue
        q = tangency_q(tf_g[m][fcols].values.astype(float))
        if q is None:
            tg_t.append(None); tg_r.append(None)
            continue
        pg = pan_g[m]
        pg = pg[pg["cusip"].isin(set(g["cusip"])) | True]
        pg = pg[np.isfinite(pg["r_dts"])].drop_duplicates("cusip")
        # restrict to bonds in the OOS prediction cross-section when available
        oc = set(oos_g[m]["cusip"])
        pg2 = pg[pg["cusip"].isin(oc)]
        if len(pg2) > 0:
            pg = pg2
        Z = pg[CHARS].fillna(0.0).values.astype(float)
        Z = np.hstack([Z, np.ones((len(Z), 1))])
        gg = gm_g[m].pivot_table(index="inst", columns="factor", values="gamma", aggfunc="first")
        gg = gg.reindex(inst_order)
        G = gg.values.astype(float)
        D = Z @ G
        A = D.T @ D
        try:
            if np.linalg.cond(A) > 1e15:
                raise np.linalg.LinAlgError
            sol = np.linalg.solve(A, q)
        except np.linalg.LinAlgError:
            sol = np.linalg.pinv(A) @ q
        book = D @ sol
        idx = pd.Index(pg["cusip"].values)
        tg_t.append(pd.Series(book, index=idx))
        tg_r.append(pd.Series(pg["r_dts"].values, index=idx))

    rows = []
    monthly = None
    for name, tg, rt in (("spread", sp_t, sp_r), ("tangency", tg_t, tg_r)):
        for gam in GAMMAS:
            gross, books = smooth_run(tg, rt, gam)
            net, raw, gs, ns, tv = evaluate(gross, books)
            rows.append({"portfolio": name, "gamma": gam, "gross_sharpe": gs,
                         "net_sharpe": ns, "turnover": tv})
            if gam == 0.0:
                if monthly is None:
                    monthly = pd.DataFrame({"month": [m.to_timestamp("M").strftime("%Y-%m-%d") for m in months]})
                if name == "spread":
                    monthly["ls_gross"] = gross
                    monthly["ls_net_19bp_scaled_weights"] = net
                    monthly["ls_turnover_raw_scaled_weights"] = raw
                else:
                    monthly["tangency_gross"] = gross
                    monthly["tangency_net_19bp_scaled_weights"] = net

    monthly.to_csv(f"{OUT}/monthly.csv", index=False)
    pd.DataFrame(rows).to_csv(f"{OUT}/smoothing.csv", index=False)


main()
