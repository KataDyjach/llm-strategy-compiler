import numpy as np
import pandas as pd
import os

IN = "/inputs/"
OUT = "/output/"
COST = 0.00189
GAMMAS = [round(0.1 * k, 1) for k in range(10)]


def to_period(s):
    return pd.to_datetime(s).astype("datetime64[ns]").dt.to_period("M")


def tangency_q(F):
    F = np.asarray(F, dtype=float)
    T = F.shape[0]
    if T < 2:
        return None
    mu = F.mean(axis=0)
    X = F - mu
    S = X.T @ X / (T - 1)
    try:
        if np.linalg.cond(S) > 1e15:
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


def main():
    os.makedirs(OUT, exist_ok=True)
    oos = pd.read_parquet(IN + "oos_predictions.parquet",
                          columns=["cusip", "date", "actual", "expected"])
    oos["per"] = to_period(oos["date"])
    oos = oos.drop_duplicates(["cusip", "per"])

    gam = pd.read_parquet(IN + "gammas.parquet")
    gam["per"] = to_period(gam["refit_month"])
    instruments = list(dict.fromkeys(gam["instrument"].tolist()))
    char_cols = [c for c in instruments if c.lower() != "const"]
    panel = pd.read_parquet(IN + "prepared_panel.parquet",
                            columns=["cusip", "date"] + char_cols)
    panel["per"] = to_period(panel["date"])
    panel = panel.drop(columns=["date"]).drop_duplicates(["cusip", "per"])

    tf = pd.read_parquet(IN + "train_factors.parquet")
    tf["per"] = to_period(tf["date"])
    fcols = ["f1", "f2", "f3", "f4", "f5"]

    months = sorted(oos["per"].unique())
    oos_g = {p: g for p, g in oos.groupby("per")}
    panel_g = {p: g for p, g in panel.groupby("per")}
    tf_g = {p: g.sort_values("position") for p, g in tf.groupby("per")}
    gam_g = {p: g for p, g in gam.groupby("per")}

    spread_targets = []   # list of Series (target weights) per month
    tang_targets = []
    rets = []             # Series of actual by cusip per month
    for p in months:
        g = oos_g[p].dropna(subset=["expected"]).reset_index(drop=True)
        r = pd.Series(g["actual"].values, index=g["cusip"].values)
        rets.append(r)
        # spread
        e = g["expected"].values
        n = len(e)
        s = np.sort(e)
        probs = (np.arange(1, n + 1) - 0.5) / n
        p80 = np.interp(0.8, probs, s)
        p20 = np.interp(0.2, probs, s)
        longm = e >= p80
        shortm = e <= p20
        w = np.zeros(n)
        if longm.sum() > 0:
            w[longm] = 1.0 / longm.sum()
        if shortm.sum() > 0:
            w[shortm] -= 1.0 / shortm.sum()
        spread_targets.append(pd.Series(w, index=g["cusip"].values))
        # tangency
        wt = None
        q = tangency_q(tf_g[p][fcols].values) if p in tf_g else None
        if q is not None and p in gam_g and p in panel_g:
            gp = gam_g[p].pivot(index="instrument", columns="factor", values="gamma")
            gp = gp.reindex(columns=[1, 2, 3, 4, 5])
            m = g[["cusip"]].merge(panel_g[p], on="cusip", how="left")
            cols = []
            for ins in gp.index:
                if ins.lower() == "const":
                    cols.append(np.ones(len(m)))
                else:
                    cols.append(m[ins].fillna(0.0).values)
            Z = np.column_stack(cols)
            D = Z @ gp.values
            A = D.T @ D
            try:
                if np.linalg.cond(A) > 1e15:
                    raise np.linalg.LinAlgError
                H = np.linalg.solve(A, D.T)
            except np.linalg.LinAlgError:
                H = np.linalg.pinv(A) @ D.T
            wt = H.T @ q
        if wt is None:
            tang_targets.append(None)
        else:
            tang_targets.append(pd.Series(wt, index=g["cusip"].values))

    def run(targets, gamma):
        T = len(targets)
        books = []
        gross = np.full(T, np.nan)
        prev = None
        for t in range(T):
            tg = targets[t]
            if tg is None:
                books.append(None)
                prev = None
                continue
            if prev is None:
                cur = tg.copy()
            else:
                pa = prev.reindex(tg.index).fillna(0.0)
                cur = (1 - gamma) * tg + gamma * pa
            books.append(cur)
            gross[t] = float((cur * rets[t].reindex(cur.index)).sum(skipna=False))
            prev = cur
        raw = np.full(T, np.nan)
        turn = np.full(T, np.nan)
        for t in range(T - 1):
            u, v = books[t], books[t + 1]
            if u is None or v is None:
                continue
            idx = u.index.union(v.index)
            ua = u.reindex(idx).fillna(0.0).values
            va = v.reindex(idx).fillna(0.0).values
            raw[t] = np.abs(va - ua).sum()
            den = np.abs(ua).sum()
            if den > 0:
                turn[t] = raw[t] / den
        net = gross - COST * raw
        return gross, net, raw, turn

    def sharpes(gross, net, turn):
        gm = np.isfinite(gross)
        gs = gross[gm]
        if len(gs) >= 2 and np.std(gs) > 0 and np.isfinite(np.std(gs)):
            gsr = np.sqrt(12) * gs.mean() / np.std(gs)
        else:
            gsr = np.nan
        mm = np.isfinite(gross) & np.isfinite(net)
        gn, nn = gross[mm], net[mm]
        if len(gn) >= 2:
            sd = np.std(gn, ddof=1)
            nsr = np.sqrt(12) * nn.mean() / sd if (np.isfinite(sd) and sd > 0) else np.nan
        else:
            nsr = np.nan
        tv = turn[np.isfinite(turn)]
        tavg = tv.mean() if len(tv) else np.nan
        return gsr, nsr, tavg

    rows = []
    monthly = pd.DataFrame({"month": [p.to_timestamp(how="end").normalize().strftime("%Y-%m-%d")
                                      for p in months]})
    for name, targets in (("spread", spread_targets), ("tangency", tang_targets)):
        for gm in GAMMAS:
            gross, net, raw, turn = run(targets, gm)
            gsr, nsr, tavg = sharpes(gross, net, turn)
            rows.append({"portfolio": name, "gamma": gm, "gross_sharpe": gsr,
                         "net_sharpe": nsr, "turnover": tavg})
            if gm == 0.0:
                if name == "spread":
                    monthly["ls_gross"] = gross
                    monthly["ls_net_19bp_scaled_weights"] = net
                    monthly["ls_turnover_raw_scaled_weights"] = raw
                else:
                    monthly["tangency_gross"] = gross
                    monthly["tangency_net_19bp_scaled_weights"] = net
    monthly = monthly[["month", "ls_gross", "ls_net_19bp_scaled_weights",
                       "ls_turnover_raw_scaled_weights", "tangency_gross",
                       "tangency_net_19bp_scaled_weights"]]
    monthly.to_csv(OUT + "monthly.csv", index=False, float_format="%.17g")
    pd.DataFrame(rows).to_csv(OUT + "smoothing.csv", index=False, float_format="%.17g")


main()
