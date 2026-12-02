import numpy as np
import pandas as pd

IN = "/inputs/"
OUT = "/output/"
COST = 0.00189

def mkey(s):
    return pd.to_datetime(s).dt.to_period("M")

oos = pd.read_parquet(IN + "oos_predictions.parquet", columns=["cusip", "date", "actual", "expected"])
oos["m"] = mkey(oos["date"])
fo = pd.read_parquet(IN + "factors_oos.parquet", columns=["date"])
fo["m"] = mkey(fo["date"])
tr = pd.read_parquet(IN + "train_factors.parquet")
tr["m"] = mkey(tr["date"])
gm = pd.read_parquet(IN + "gammas.parquet")
gm["m"] = mkey(gm["refit_month"].astype(str))

chars = ["age", "coupon", "fce_val", "bp", "dte", "mom6_eq", "ep", "mcap", "eq_vol", "firm_debt",
         "mom6_m", "mom6_ind", "mom6_rat", "bk_lev", "mkt_lev", "turn_vol", "op_lev", "prof",
         "prof_chg", "rating", "d2d", "bond_skew_m", "mom6_spread", "spread_to_d2d",
         "bond_vol_m", "var_m", "vix_beta", "oas", "spread_dur"]
panel = pd.read_parquet(IN + "prepared_panel.parquet", columns=["cusip", "date"] + chars)
panel["m"] = mkey(panel["date"])
panel = panel.drop(columns=["date"])

oos = oos.merge(panel, on=["cusip", "m"], how="left")
oos = oos.dropna(subset=["actual", "expected"])
oos[chars] = oos[chars].fillna(0.0)

months = sorted(set(fo["m"]) & set(oos["m"]))
fcols = ["f1", "f2", "f3", "f4", "f5"]

grp = {m: g for m, g in oos.groupby("m")}
gg = {m: g for m, g in gm.groupby("m")}
tg = {m: g for m, g in tr.groupby("m")}

targets = {"spread": [], "tangency": []}  # list of (month, Series target weights, Series returns)

for m in months:
    g = grp[m].sort_values(["cusip"], kind="mergesort").reset_index(drop=True)
    cus = g["cusip"].values
    r = g["actual"].values
    N = len(g)
    # spread
    order = np.lexsort((np.arange(N), -g["expected"].values))
    n = max(1, int(round(N / 5.0)))
    w = np.zeros(N)
    w[order[:n]] = 1.0 / n
    w[order[N - n:]] = -1.0 / n
    targets["spread"].append((m, pd.Series(w, index=cus), pd.Series(r, index=cus)))
    # tangency
    t = tg[m].sort_values("position")
    F = t[fcols].values
    mu = F.mean(axis=0)
    S = np.cov(F, rowvar=False)
    q = np.linalg.solve(S, mu)
    q = q * 0.01 / np.sqrt(q @ S @ q)
    G = gg[m].pivot(index="instrument", columns="factor", values="gamma")
    G = G.reindex(columns=sorted(G.columns))
    Z = np.empty((N, len(G.index)))
    for j, ins in enumerate(G.index):
        if str(ins).lower() == "const":
            Z[:, j] = 1.0
        else:
            Z[:, j] = g[ins].values
    D = Z @ G.values
    wt = D @ np.linalg.solve(D.T @ D, q)
    targets["tangency"].append((m, pd.Series(wt, index=cus), pd.Series(r, index=cus)))

def run(book, gamma):
    gross, net, raw_l, turn_l = [], [], [], []
    prev = None
    for k, (m, wt, r) in enumerate(book):
        if prev is None:
            w = wt.copy()
            raw = np.nan
            tn = np.nan
        else:
            pv = prev.reindex(wt.index).fillna(0.0)
            w = (1 - gamma) * wt + gamma * pv
            gone = prev[~prev.index.isin(wt.index)]
            raw = float(np.abs(w - pv).sum() + np.abs(gone).sum())
            den = float(np.abs(prev).sum())
            tn = raw / den if den > 0 else np.nan
        gr = float((w * r.reindex(w.index)).sum())
        gross.append(gr)
        net.append(gr - COST * (0.0 if np.isnan(raw) else raw))
        raw_l.append(raw)
        turn_l.append(tn)
        prev = w
    return np.array(gross), np.array(net), np.array(raw_l), np.array(turn_l)

def sharpe(x):
    return float(np.mean(x) / np.std(x, ddof=1) * np.sqrt(12))

res = {}
rows = []
for pname in ["spread", "tangency"]:
    for gam in [round(0.1 * i, 1) for i in range(10)]:
        gr, nt, raw, tn = run(targets[pname], gam)
        rows.append({"portfolio": pname, "gamma": gam, "gross_sharpe": sharpe(gr),
                     "net_sharpe": sharpe(nt), "turnover": float(np.nanmean(tn))})
        if gam == 0.0:
            res[pname] = (gr, nt, raw)

import os
os.makedirs(OUT, exist_ok=True)
mon = pd.DataFrame({
    "month": [m.to_timestamp(how="end").normalize().strftime("%Y-%m-%d") for m in months],
    "ls_gross": res["spread"][0],
    "ls_net_19bp_scaled_weights": res["spread"][1],
    "ls_turnover_raw_scaled_weights": res["spread"][2],
    "tangency_gross": res["tangency"][0],
    "tangency_net_19bp_scaled_weights": res["tangency"][1],
})
mon.to_csv(OUT + "monthly.csv", index=False)
pd.DataFrame(rows).to_csv(OUT + "smoothing.csv", index=False)
