import numpy as np
import pandas as pd
import os

COST = 0.00189
GAMMAS = [round(0.1 * k, 1) for k in range(10)]


def to_me(s):
    return pd.to_datetime(s).dt.to_period("M").dt.to_timestamp("M").dt.normalize().astype("datetime64[ns]")


def interp_q(sorted_vals, p):
    n = len(sorted_vals)
    probs = (np.arange(1, n + 1) - 0.5) / n
    return float(np.interp(p, probs, sorted_vals))


def tangency_q(F):
    T = F.shape[0]
    if T < 2:
        return None
    mu = F.mean(axis=0)
    X = F - mu
    S = X.T @ X / (T - 1)
    try:
        if np.linalg.matrix_rank(S) < S.shape[0]:
            raise np.linalg.LinAlgError
        h = np.linalg.solve(S, mu)
    except np.linalg.LinAlgError:
        h = np.linalg.pinv(S) @ mu
    s = h.sum()
    if not np.isfinite(s) or s == 0 or not np.all(np.isfinite(h)):
        return None
    u = h / s
    if u @ mu < 0:
        u = -u
    var = u @ S @ u
    if not np.isfinite(var) or var <= 0:
        return None
    return 0.01 * u / np.sqrt(var)


def raw_turn(u, v):
    idx = u.index.union(v.index)
    a = u.reindex(idx).fillna(0.0).values
    b = v.reindex(idx).fillna(0.0).values
    return float(np.abs(b - a).sum())


def smooth_books(targets, months, g):
    books = {}
    prev = None
    for m in months:
        t = targets.get(m)
        if t is None:
            books[m] = None
            prev = None
            continue
        if prev is None:
            w = t.copy()
        else:
            w = (1 - g) * t + g * prev.reindex(t.index).fillna(0.0)
        books[m] = w
        prev = w
    return books


def evaluate(books, rets, months):
    n = len(months)
    gross = np.full(n, np.nan)
    net = np.full(n, np.nan)
    raw = np.full(n, np.nan)
    tov = []
    for i, m in enumerate(months):
        w = books.get(m)
        if w is None:
            continue
        r = rets[m].reindex(w.index)
        gross[i] = float(np.nansum(w.values * r.values)) if len(w) else np.nan
        if i + 1 < n and books.get(months[i + 1]) is not None:
            v = books[months[i + 1]]
            rw = raw_turn(w, v)
            raw[i] = rw
            den = float(np.abs(w.values).sum())
            if den > 0:
                tov.append(rw / den)
            if np.isfinite(gross[i]):
                net[i] = gross[i] - COST * rw
    return gross, net, raw, (float(np.mean(tov)) if tov else np.nan)


def sharpes(gross, net):
    gm = np.isfinite(gross)
    gs = np.nan
    if gm.sum() >= 2:
        x = gross[gm]
        sd = x.std(ddof=0)
        if np.isfinite(sd) and sd > 0:
            gs = np.sqrt(12) * x.mean() / sd
    mm = np.isfinite(gross) & np.isfinite(net)
    ns = np.nan
    if mm.sum() >= 2:
        sd = gross[mm].std(ddof=1)
        if np.isfinite(sd) and sd > 0:
            ns = np.sqrt(12) * net[mm].mean() / sd
    return gs, ns


def main():
    inp = "/inputs/"
    oos = pd.read_parquet(inp + "oos_predictions.parquet", columns=["cusip", "date", "actual", "expected"])
    oos["date"] = to_me(oos["date"])
    fo = pd.read_parquet(inp + "factors_oos.parquet")
    fo["date"] = to_me(fo["date"])
    fo = fo.set_index("date").sort_index()
    tf = pd.read_parquet(inp + "train_factors.parquet")
    tf["date"] = to_me(tf["date"])
    gm = pd.read_parquet(inp + "gammas.parquet")
    gm["month"] = to_me(gm["refit_month"])

    months = sorted(oos["date"].unique())
    months = [pd.Timestamp(m) for m in months]
    fcols = ["f1", "f2", "f3", "f4", "f5"]

    instruments = list(gm["instrument"].unique())
    char_cols = [c for c in instruments if c.lower() != "const"]
    panel = pd.read_parquet(inp + "prepared_panel.parquet", columns=["cusip", "date", "r_dts"] + char_cols)
    panel["date"] = to_me(panel["date"])
    panel = panel[panel["date"].isin(months)]

    spread_t, spread_r = {}, {}
    tang_t, tang_r = {}, {}
    q_by_m = {}
    tang_gross_factor = {}

    oos_g = {k: v for k, v in oos.groupby("date")}
    pan_g = {k: v for k, v in panel.groupby("date")}
    tf_g = {k: v for k, v in tf.groupby("date")}
    gm_g = {k: v for k, v in gm.groupby("month")}

    for m in months:
        d = oos_g[m]
        d = d[np.isfinite(d["expected"].values)]
        d = d.drop_duplicates("cusip").set_index("cusip")
        spread_r[m] = d["actual"]
        e = d["expected"].values
        if len(e) > 0:
            s = np.sort(e)
            hi = interp_q(s, 0.8)
            lo = interp_q(s, 0.2)
            lg = e >= hi
            sh = e <= lo
            w = np.zeros(len(e))
            if lg.sum() > 0:
                w[lg] = 1.0 / lg.sum()
            if sh.sum() > 0:
                w[sh] -= 1.0 / sh.sum()
            spread_t[m] = pd.Series(w, index=d.index)

        # tangency
        q = None
        if m in tf_g:
            q = tangency_q(tf_g[m][fcols].values.astype(float))
        q_by_m[m] = q
        if q is not None and m in fo.index:
            tang_gross_factor[m] = float(np.dot(q, fo.loc[m, fcols].values.astype(float)))
        if q is None or m not in pan_g or m not in gm_g:
            continue
        p = pan_g[m].drop_duplicates("cusip")
        G = gm_g[m].pivot(index="instrument", columns="factor", values="gamma")
        G = G.reindex(columns=[1, 2, 3, 4, 5])
        Z = np.column_stack([
            np.ones(len(p)) if ins.lower() == "const" else p[ins].fillna(0.0).values
            for ins in G.index
        ])
        D = Z @ G.values
        A = D.T @ D
        try:
            if np.linalg.matrix_rank(A) < A.shape[0]:
                raise np.linalg.LinAlgError
            H = np.linalg.solve(A, D.T)
        except np.linalg.LinAlgError:
            H = np.linalg.pinv(A) @ D.T
        w = H.T @ q
        idx = pd.Index(p["cusip"].values)
        tang_t[m] = pd.Series(w, index=idx)
        tang_r[m] = pd.Series(p["r_dts"].values, index=idx)

    rows = []
    monthly = None
    for name, targets, rets in (("spread", spread_t, spread_r), ("tangency", tang_t, tang_r)):
        for g in GAMMAS:
            books = smooth_books(targets, months, g)
            gross, net, raw, tov = evaluate(books, rets, months)
            gs, ns = sharpes(gross, net)
            rows.append({"portfolio": name, "gamma": g, "gross_sharpe": gs,
                         "net_sharpe": ns, "turnover": tov})
            if g == 0.0:
                if name == "spread":
                    monthly = pd.DataFrame({"month": months, "ls_gross": gross,
                                            "ls_net_19bp_scaled_weights": net,
                                            "ls_turnover_raw_scaled_weights": raw})
                else:
                    tg = gross.copy()
                    tn = net.copy()
                    for i, m in enumerate(months):
                        if m in tang_gross_factor and np.isfinite(tang_gross_factor[m]):
                            fg = tang_gross_factor[m]
                            if np.isfinite(raw[i]):
                                tn[i] = fg - COST * raw[i]
                            tg[i] = fg
                    monthly["tangency_gross"] = tg
                    monthly["tangency_net_19bp_scaled_weights"] = tn

    monthly["month"] = pd.to_datetime(monthly["month"]).dt.strftime("%Y-%m-%d")
    os.makedirs("/output", exist_ok=True)
    monthly.to_csv("/output/monthly.csv", index=False, float_format="%.17g")
    pd.DataFrame(rows).to_csv("/output/smoothing.csv", index=False, float_format="%.17g")


if __name__ == "__main__":
    main()
