import numpy as np
import pandas as pd

IN = "/inputs/"
OUT = "/output/"
COST = 0.00189

def mend(s):
    return pd.to_datetime(s).astype("datetime64[ns]")

oos = pd.read_parquet(IN + "oos_predictions.parquet", columns=["cusip", "date", "actual", "expected"])
oos["date"] = mend(oos["date"])
oos = oos.dropna(subset=["actual", "expected"])

fac = pd.read_parquet(IN + "factors_oos.parquet")
fac["date"] = mend(fac["date"])
tr = pd.read_parquet(IN + "train_factors.parquet")
tr["date"] = mend(tr["date"])
gam = pd.read_parquet(IN + "gammas.parquet")
gam["per"] = pd.to_datetime(gam["refit_month"]).dt.to_period("M")

fcols = ["f1", "f2", "f3", "f4", "f5"]
instr = sorted(gam["instrument"].unique(), key=lambda s: (s.lower() == "const", s))
chars = [c for c in instr if c.lower() != "const"]
panel = pd.read_parquet(IN + "prepared_panel.parquet", columns=["cusip", "date"] + chars)
panel["date"] = mend(panel["date"])
panel = panel.merge(oos[["cusip", "date"]], on=["cusip", "date"], how="inner")
panel[chars] = panel[chars].fillna(0.0)
panel = panel.drop_duplicates(["cusip", "date"])
pgroups = {d: g for d, g in panel.groupby("date")}

dates = sorted(oos["date"].unique())
ogroups = {d: g for d, g in oos.groupby("date")}

spread_t, tang_t, rets = {}, {}, {}
for d in dates:
    d = pd.Timestamp(d)
    g = ogroups[d].drop_duplicates("cusip").set_index("cusip")
    r = g["actual"]
    rets[d] = r
    # spread target
    hi = g["expected"].quantile(0.8)
    lo = g["expected"].quantile(0.2)
    longs = g.index[g["expected"] >= hi]
    shorts = g.index[g["expected"] <= lo]
    w = pd.concat([pd.Series(1.0 / len(longs), index=longs),
                   pd.Series(-1.0 / len(shorts), index=shorts)])
    spread_t[d] = w
    # tangency
    t = tr[tr["date"] == d]
    F = t[fcols].values
    mu = F.mean(0)
    S = np.atleast_2d(np.cov(F, rowvar=False))
    wf = np.linalg.solve(S, mu)
    q = wf * 0.01 / np.sqrt(wf @ S @ wf)
    gg = gam[gam["per"] == d.to_period("M")]
    G = gg.pivot(index="instrument", columns="factor", values="gamma")
    p = pgroups[d].set_index("cusip")
    p = p.loc[p.index.intersection(r.index)]
    Z = np.column_stack([np.ones(len(p)) if c.lower() == "const" else p[c].values
                         for c in G.index])
    D = Z @ G.values
    H = np.linalg.pinv(D.T @ D) @ D.T          # 5 x N
    wb = H.T @ q
    tang_t[d] = pd.Series(wb, index=p.index)
    # restrict return series for tangency book is handled via cross-section reindex

def run(targets, gamma):
    prev = None
    gross, raw, turn = [], [], []
    for d in [pd.Timestamp(x) for x in dates]:
        r = rets[d]
        tgt = targets[d]
        cs = tgt.index.union(prev.index).intersection(r.index) if prev is not None else tgt.index.intersection(r.index)
        if prev is None:
            w = tgt.reindex(cs).fillna(0.0)
            raw.append(np.nan)
            turn.append(np.nan)
        else:
            w = (1 - gamma) * tgt.reindex(cs).fillna(0.0) + gamma * prev.reindex(cs).fillna(0.0)
            u = prev.index.union(w.index)
            rw = (w.reindex(u).fillna(0.0) - prev.reindex(u).fillna(0.0)).abs().sum()
            raw.append(rw)
            turn.append(rw / prev.abs().sum())
        gross.append((w * r.reindex(w.index)).sum())
        prev = w
    gross = np.array(gross)
    raw = np.array(raw)
    net = gross - COST * np.nan_to_num(raw, nan=0.0)
    return gross, net, raw, np.array(turn)

def sharpe(x):
    return np.sqrt(12) * np.mean(x) / np.std(x, ddof=1)

grid = [round(0.1 * i, 1) for i in range(10)]
rows = []
monthly = None
for name, tg in (("spread", spread_t), ("tangency", tang_t)):
    for g in grid:
        gr, nt, rw, tn = run(tg, g)
        rows.append(dict(portfolio=name, gamma=g, gross_sharpe=sharpe(gr),
                         net_sharpe=sharpe(nt), turnover=np.nanmean(tn)))
        if g == 0.0:
            if name == "spread":
                monthly = pd.DataFrame({"month": [pd.Timestamp(x).strftime("%Y-%m-%d") for x in dates],
                                        "ls_gross": gr, "ls_net_19bp_scaled_weights": nt,
                                        "ls_turnover_raw_scaled_weights": rw})
            else:
                monthly["tangency_gross"] = gr
                monthly["tangency_net_19bp_scaled_weights"] = nt

import os
os.makedirs(OUT, exist_ok=True)
monthly.to_csv(OUT + "monthly.csv", index=False)
pd.DataFrame(rows).to_csv(OUT + "smoothing.csv", index=False)
