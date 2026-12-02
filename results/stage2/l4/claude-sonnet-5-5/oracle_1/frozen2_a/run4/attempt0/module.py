import numpy as np
import pandas as pd

INP = "/inputs/"
OUT = "/output/"
COST = 0.00189

def mkey(s):
    return pd.to_datetime(s).dt.to_period("M")

oos = pd.read_parquet(INP + "oos_predictions.parquet", columns=["cusip", "date", "actual", "expected"])
oos["date"] = pd.to_datetime(oos["date"]).astype("datetime64[ns]")
oos["m"] = mkey(oos["date"])
oos = oos.dropna(subset=["actual", "expected"])

gam = pd.read_parquet(INP + "gammas.parquet")
gam["m"] = mkey(gam["refit_month"])
tf = pd.read_parquet(INP + "train_factors.parquet")
tf["m"] = mkey(tf["date"])
fcols = ["f1", "f2", "f3", "f4", "f5"]

chars = [c for c in pd.read_parquet(INP + "prepared_panel.parquet").columns
         if c not in ("cusip", "date", "r_dts", "r_exc", "scale_den")]
panel = pd.read_parquet(INP + "prepared_panel.parquet", columns=["cusip", "date"] + chars)
panel["m"] = mkey(panel["date"])
panel = panel.drop(columns=["date"])

months = sorted(oos["m"].unique())
oos_g = {m: g for m, g in oos.groupby("m")}
pan_g = {m: g for m, g in panel.groupby("m")}
gam_g = {m: g for m, g in gam.groupby("m")}
tf_g = {m: g for m, g in tf.groupby("m")}

spread_targets = {}   # m -> Series (cusip -> weight)
tang_targets = {}
rets = {}             # m -> Series (cusip -> actual)

for m in months:
    g = oos_g[m].drop_duplicates("cusip").set_index("cusip")
    r = g["actual"]
    rets[m] = r
    # spread
    e = g["expected"]
    hi = e >= e.quantile(0.8)
    lo = e <= e.quantile(0.2)
    w = pd.Series(0.0, index=g.index)
    nl, ns = hi.sum(), lo.sum()
    if nl > 0 and ns > 0:
        w[hi] = 1.0 / nl
        w[lo] = -1.0 / ns
    spread_targets[m] = w
    # tangency
    G = gam_g[m].copy()
    Gm = G.pivot(index="instrument", columns="factor", values="gamma")
    Gm = Gm[sorted(Gm.columns)]
    p = pan_g[m].drop_duplicates("cusip").set_index("cusip")
    idx = g.index.intersection(p.index)
    Z = p.loc[idx, chars].fillna(0.0)
    Z["const"] = 1.0
    Z = Z[list(Gm.index)] if set(Gm.index) <= set(Z.columns) else Z.reindex(columns=Gm.index, fill_value=0.0)
    D = Z.values @ Gm.values
    t = tf_g[m][fcols].values
    mu = t.mean(axis=0)
    S = np.cov(t, rowvar=False)
    wf = np.linalg.solve(S, mu)
    q = wf * 0.01 / np.sqrt(wf @ S @ wf)
    bw = D @ np.linalg.solve(D.T @ D, q)
    tang_targets[m] = pd.Series(bw, index=idx)

def run(targets, gamma):
    prev = None
    gross, net, raw_l, to_l = [], [], [], []
    for m in months:
        tgt = targets[m]
        r = rets[m]
        if prev is None:
            new = tgt.copy()
            raw = np.nan
            ratio = np.nan
        else:
            u = prev.index.union(tgt.index)
            new = (1 - gamma) * tgt.reindex(u, fill_value=0.0) + gamma * prev.reindex(u, fill_value=0.0)
            new = new[new.index.isin(r.index)]
            u2 = prev.index.union(new.index)
            raw = (new.reindex(u2, fill_value=0.0) - prev.reindex(u2, fill_value=0.0)).abs().sum()
            den = prev.abs().sum()
            ratio = raw / den if den > 0 else np.nan
        new = new[new != 0] if gamma == 0 else new
        gr = float((new * r.reindex(new.index)).sum())
        gross.append(gr)
        c = 0.0 if np.isnan(raw) else COST * raw
        net.append(gr - c)
        raw_l.append(raw)
        to_l.append(ratio)
        prev = new
    return np.array(gross), np.array(net), np.array(raw_l), np.array(to_l)

def sharpe(x):
    return np.sqrt(12) * np.mean(x) / np.std(x, ddof=1)

grid = [round(0.1 * i, 1) for i in range(10)]
rows = []
monthly = None
for name, targets in (("spread", spread_targets), ("tangency", tang_targets)):
    for gm in grid:
        gr, nt, raw, to = run(targets, gm)
        rows.append(dict(portfolio=name, gamma=gm, gross_sharpe=sharpe(gr),
                         net_sharpe=sharpe(nt), turnover=np.nanmean(to)))
        if gm == 0:
            if name == "spread":
                monthly = pd.DataFrame({
                    "month": [m.to_timestamp(how="end").normalize().strftime("%Y-%m-%d") for m in months],
                    "ls_gross": gr, "ls_net_19bp_scaled_weights": nt,
                    "ls_turnover_raw_scaled_weights": raw})
            else:
                monthly["tangency_gross"] = gr
                monthly["tangency_net_19bp_scaled_weights"] = nt

import os
os.makedirs(OUT, exist_ok=True)
monthly.to_csv(OUT + "monthly.csv", index=False)
pd.DataFrame(rows).to_csv(OUT + "smoothing.csv", index=False)
