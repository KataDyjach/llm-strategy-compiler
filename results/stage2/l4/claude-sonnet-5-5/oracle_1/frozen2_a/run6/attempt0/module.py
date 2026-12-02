import numpy as np
import pandas as pd

IN = "/inputs/"
OUT = "/output/"
COST = 0.00189
CHARS = ["age", "coupon", "fce_val", "bp", "dte", "mom6_eq", "ep", "mcap", "eq_vol",
         "firm_debt", "mom6_m", "mom6_ind", "mom6_rat", "bk_lev", "mkt_lev", "turn_vol",
         "op_lev", "prof", "prof_chg", "rating", "d2d", "bond_skew_m", "mom6_spread",
         "spread_to_d2d", "bond_vol_m", "var_m", "vix_beta", "oas", "spread_dur"]


def mkey(s):
    return pd.to_datetime(s).dt.to_period("M")


def main():
    pred = pd.read_parquet(IN + "oos_predictions.parquet", columns=["cusip", "date", "actual", "expected"])
    pred["m"] = mkey(pred["date"])
    pred = pred.dropna(subset=["actual", "expected"]).drop_duplicates(["cusip", "m"])

    panel = pd.read_parquet(IN + "prepared_panel.parquet", columns=["cusip", "date"] + CHARS)
    panel["m"] = mkey(panel["date"])
    panel = panel.drop(columns="date").drop_duplicates(["cusip", "m"])

    tr = pd.read_parquet(IN + "train_factors.parquet")
    tr["m"] = mkey(tr["date"])
    fcols = ["f1", "f2", "f3", "f4", "f5"]

    g = pd.read_parquet(IN + "gammas.parquet")
    g["m"] = mkey(g["refit_month"])
    g["instrument"] = g["instrument"].astype(str)

    months = sorted(pred["m"].unique())
    pred_g = {m: d for m, d in pred.groupby("m")}
    panel_g = {m: d for m, d in panel[panel["m"].isin(months)].groupby("m")}
    tr_g = {m: d for m, d in tr.groupby("m")}
    tr_months = sorted(tr_g.keys())
    g_g = {m: d for m, d in g.groupby("m")}

    spread_targets, tang_targets, rets = {}, {}, {}
    for m in months:
        p = pred_g[m]
        r = p.set_index("cusip")["actual"]
        # spread target
        e = p["expected"].values
        hi = np.quantile(e, 0.8)
        lo = np.quantile(e, 0.2)
        longm = e >= hi
        shortm = e <= lo
        w = np.zeros(len(p))
        if longm.sum() > 0:
            w[longm] = 1.0 / longm.sum()
        if shortm.sum() > 0:
            w[shortm] -= 1.0 / shortm.sum()
        spread_targets[m] = pd.Series(w, index=p["cusip"].values)

        # tangency
        tm = m if m in tr_g else max([x for x in tr_months if x <= m])
        F = tr_g[tm][fcols].values
        mu = F.mean(axis=0)
        S = np.cov(F, rowvar=False)
        x = np.linalg.solve(S, mu)
        q = 0.01 * x / np.sqrt(mu @ x)

        gm = g_g[m]
        names = list(gm["instrument"].unique())
        G = np.zeros((len(CHARS) + 1, 5))
        for j, c in enumerate(CHARS + ["const"]):
            sub = gm[gm["instrument"].str.lower() == c.lower()]
            for _, row in sub.iterrows():
                G[j, int(row["factor"]) - 1] = row["gamma"]
        z = p[["cusip"]].merge(panel_g[m], on="cusip", how="left")
        Z = z[CHARS].fillna(0.0).values
        Z = np.hstack([Z, np.ones((len(Z), 1))])
        D = Z @ G
        wt = D @ np.linalg.solve(D.T @ D, q)
        tang_targets[m] = pd.Series(wt, index=p["cusip"].values)
        rets[m] = r

    def run(targets, gamma):
        prev = None
        gross, raw, turn = [], [], []
        for m in months:
            t = targets[m]
            r = rets[m]
            if prev is None:
                cur = t.copy()
                raw.append(np.nan)
                turn.append(np.nan)
            else:
                cur = (1 - gamma) * t + gamma * prev.reindex(t.index).fillna(0.0)
                u = prev.index.union(cur.index)
                diff = (cur.reindex(u, fill_value=0.0) - prev.reindex(u, fill_value=0.0)).abs().sum()
                raw.append(diff)
                den = prev.abs().sum()
                turn.append(diff / den if den > 0 else np.nan)
            gross.append((cur * r.reindex(cur.index)).sum())
            prev = cur
        gross = np.array(gross)
        raw = np.array(raw)
        net = gross - COST * np.nan_to_num(raw, nan=0.0)
        return gross, net, raw, np.nanmean(turn)

    def sharpe(x):
        return np.mean(x) / np.std(x, ddof=1) * np.sqrt(12)

    rows = []
    monthly = {}
    for name, targets in [("spread", spread_targets), ("tangency", tang_targets)]:
        for gm_ in [round(0.1 * k, 1) for k in range(10)]:
            gr, ne, rw, tu = run(targets, gm_)
            rows.append({"portfolio": name, "gamma": gm_, "gross_sharpe": sharpe(gr),
                         "net_sharpe": sharpe(ne), "turnover": tu})
            if gm_ == 0.0:
                monthly[name] = (gr, ne, rw)

    out = pd.DataFrame({
        "month": [m.to_timestamp(how="end").normalize().strftime("%Y-%m-%d") for m in months],
        "ls_gross": monthly["spread"][0],
        "ls_net_19bp_scaled_weights": monthly["spread"][1],
        "ls_turnover_raw_scaled_weights": monthly["spread"][2],
        "tangency_gross": monthly["tangency"][0],
        "tangency_net_19bp_scaled_weights": monthly["tangency"][1],
    })
    out.to_csv(OUT + "monthly.csv", index=False)
    pd.DataFrame(rows).to_csv(OUT + "smoothing.csv", index=False)


main()
