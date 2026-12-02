import numpy as np
import pandas as pd
import os

IN = "/inputs/"
OUT = "/output/"
os.makedirs(OUT, exist_ok=True)
COST = 0.00189
GAMMAS = [round(0.1 * k, 1) for k in range(10)]

# ---------- load ----------
oos = pd.read_parquet(IN + "oos_predictions.parquet", columns=["cusip", "date", "actual", "expected"])
oos["date"] = pd.to_datetime(oos["date"]).astype("datetime64[ns]")
oos = oos.dropna(subset=["actual", "expected"])

tf = pd.read_parquet(IN + "train_factors.parquet")
tf["date"] = pd.to_datetime(tf["date"]).astype("datetime64[ns]")

gm = pd.read_parquet(IN + "gammas.parquet")
gm["period"] = pd.to_datetime(gm["refit_month"]).dt.to_period("M")
instruments = [i for i in gm["instrument"].unique()]
chars = [i for i in instruments if i != "const"]

panel = pd.read_parquet(IN + "prepared_panel.parquet", columns=["cusip", "date"] + chars)
panel["date"] = pd.to_datetime(panel["date"]).astype("datetime64[ns]")

dates = sorted(oos["date"].unique())
panel = panel[panel["date"].isin(dates)]
oos = oos.merge(panel, on=["cusip", "date"], how="left")

codes, uniq = pd.factorize(oos["cusip"])
oos["code"] = codes
M = len(uniq)
fcols = ["f1", "f2", "f3", "f4", "f5"]

# ---------- target books ----------
spread_t = []   # (idx, weights, returns)
tang_t = []
for d in dates:
    g = oos[oos["date"] == d]
    idx = g["code"].values
    r = g["actual"].values
    e = g["expected"].values
    # spread
    hi = np.quantile(e, 0.8)
    lo = np.quantile(e, 0.2)
    lg = e >= hi
    sh = e <= lo
    w = np.zeros(len(g))
    w[lg] = 1.0 / lg.sum()
    w[sh] = -1.0 / sh.sum()
    spread_t.append((idx, w, r))

    # tangency
    per = pd.Timestamp(d).to_period("M")
    G = gm[gm["period"] == per]
    Gm = G.pivot(index="instrument", columns="factor", values="gamma").loc[instruments].values
    Z = np.column_stack([
        np.ones(len(g)) if i == "const" else g[i].fillna(0.0).values for i in instruments
    ])
    D = Z @ Gm
    t = tf[tf["date"] == d].sort_values("position")[fcols].values
    mu = t.mean(axis=0)
    S = np.cov(t, rowvar=False)
    q = np.linalg.solve(S, mu)
    q = q * 0.01 / np.sqrt(q @ S @ q)
    wt = D @ np.linalg.solve(D.T @ D, q)   # H' q
    tang_t.append((idx, wt, r))


def run(books, gamma):
    prev = None
    gross, raw, tov = [], [], []
    for idx, wtar, r in books:
        tgt = np.zeros(M)
        tgt[idx] = wtar
        if prev is None:
            new = tgt
            raw.append(np.nan)
            tov.append(np.nan)
        else:
            new = (1 - gamma) * tgt + gamma * prev
            mask = np.zeros(M, dtype=bool)
            mask[idx] = True
            new = np.where(mask, new, 0.0)   # only bonds with a return this month can be held
            rw = np.abs(new - prev).sum()
            raw.append(rw)
            tov.append(rw / np.abs(prev).sum())
        wv = new[idx]
        gross.append(float(wv @ r))
        prev = new
    gross = np.array(gross)
    raw = np.array(raw)
    net = gross - COST * raw
    return gross, net, raw, np.array(tov)


def sharpe(x):
    x = x[~np.isnan(x)]
    return x.mean() / x.std(ddof=1) * np.sqrt(12)


rows = []
monthly = None
res = {}
for name, books in [("spread", spread_t), ("tangency", tang_t)]:
    for gma in GAMMAS:
        gr, ne, rw, tv = run(books, gma)
        rows.append(dict(portfolio=name, gamma=gma, gross_sharpe=sharpe(gr),
                         net_sharpe=sharpe(ne), turnover=np.nanmean(tv)))
        if gma == 0.0:
            res[name] = (gr, ne, rw)

monthly = pd.DataFrame({
    "month": [pd.Timestamp(d).strftime("%Y-%m-%d") for d in dates],
    "ls_gross": res["spread"][0],
    "ls_net_19bp_scaled_weights": res["spread"][1],
    "ls_turnover_raw_scaled_weights": res["spread"][2],
    "tangency_gross": res["tangency"][0],
    "tangency_net_19bp_scaled_weights": res["tangency"][1],
})
monthly.to_csv(OUT + "monthly.csv", index=False)
pd.DataFrame(rows).to_csv(OUT + "smoothing.csv", index=False)
