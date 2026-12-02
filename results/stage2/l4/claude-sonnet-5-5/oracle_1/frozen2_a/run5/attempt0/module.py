import numpy as np
import pandas as pd

IN = "/inputs/"
OUT = "/output/"
COST = 0.00189

oos = pd.read_parquet(IN + "oos_predictions.parquet",
                      columns=["cusip", "date", "actual", "expected"])
oos["date"] = pd.to_datetime(oos["date"]).astype("datetime64[ns]")
oos = oos.drop_duplicates(["cusip", "date"])

chars = ["age", "coupon", "fce_val", "bp", "dte", "mom6_eq", "ep", "mcap", "eq_vol",
         "firm_debt", "mom6_m", "mom6_ind", "mom6_rat", "bk_lev", "mkt_lev", "turn_vol",
         "op_lev", "prof", "prof_chg", "rating", "d2d", "bond_skew_m", "mom6_spread",
         "spread_to_d2d", "bond_vol_m", "var_m", "vix_beta", "oas", "spread_dur"]
panel = pd.read_parquet(IN + "prepared_panel.parquet", columns=["cusip", "date"] + chars)
panel["date"] = pd.to_datetime(panel["date"]).astype("datetime64[ns]")
panel = panel.drop_duplicates(["cusip", "date"])

tf = pd.read_parquet(IN + "train_factors.parquet")
tf["date"] = pd.to_datetime(tf["date"]).astype("datetime64[ns]")
fc = ["f1", "f2", "f3", "f4", "f5"]

gam = pd.read_parquet(IN + "gammas.parquet")
gam["m"] = pd.to_datetime(gam["refit_month"]).dt.to_period("M")

months = sorted(oos["date"].unique())
tf_groups = {d: g for d, g in tf.groupby("date")}
gam_groups = {m: g for m, g in gam.groupby("m")}
panel_groups = {d: g for d, g in panel.groupby("date")}
oos_groups = {d: g for d, g in oos.groupby("date")}

spread_targets = []   # (cusips array, weights, returns)
tang_targets = []

for d in months:
    o = oos_groups[d]
    cus = o["cusip"].values
    r = o["actual"].values.astype(float)
    e = o["expected"].values.astype(float)
    # spread
    hi = np.nanquantile(e, 0.8)
    lo = np.nanquantile(e, 0.2)
    longm = e >= hi
    shortm = e <= lo
    w = np.zeros(len(o))
    if longm.sum() > 0:
        w[longm] = 1.0 / longm.sum()
    if shortm.sum() > 0:
        w[shortm] -= 1.0 / shortm.sum()
    spread_targets.append((cus, w, r))

    # tangency
    g = tf_groups[d]
    F = g[fc].values
    mu = F.mean(axis=0)
    S = np.cov(F, rowvar=False)
    wf = np.linalg.solve(S, mu)
    q = wf * 0.01 / np.sqrt(wf @ S @ wf)

    gg = gam_groups[pd.Timestamp(d).to_period("M")]
    G = gg.pivot(index="instrument", columns="factor", values="gamma")
    G = G[sorted(G.columns)]
    p = panel_groups[d].set_index("cusip")
    p = p.reindex(cus)
    cols = []
    for ins in G.index:
        if ins == "const":
            cols.append(np.ones(len(cus)))
        else:
            cols.append(np.nan_to_num(p[ins].values.astype(float), nan=0.0))
    Z = np.column_stack(cols)
    D = Z @ G.values
    DtD = D.T @ D
    wt = D @ np.linalg.lstsq(DtD, q, rcond=None)[0]
    tang_targets.append((cus, wt, r))


def run(targets, gamma):
    gross, raw_l, turn = [], [], []
    prev = None
    for cus, wt, r in targets:
        if prev is None:
            w = wt.copy()
            raw = np.nan
            tn = np.nan
        else:
            pa = prev.reindex(cus).fillna(0.0).values
            w = (1 - gamma) * wt + gamma * pa
            inset = prev.index.isin(cus)
            dropped = np.abs(prev.values[~inset]).sum()
            raw = np.abs(w - pa).sum() + dropped
            den = np.abs(prev.values).sum()
            tn = raw / den if den > 0 else np.nan
        gross.append(float(np.dot(w, r)))
        raw_l.append(raw)
        turn.append(tn)
        prev = pd.Series(w, index=cus)
    gross = np.array(gross)
    raw_a = np.array(raw_l, dtype=float)
    net = gross - COST * np.nan_to_num(raw_a, nan=0.0)
    return gross, net, raw_a, np.array(turn, dtype=float)


def sharpe(x):
    return np.sqrt(12) * np.mean(x) / np.std(x, ddof=1)


res = {}
rows = []
for name, tg in (("spread", spread_targets), ("tangency", tang_targets)):
    for k in range(10):
        gm = k / 10.0
        gross, net, raw, tn = run(tg, gm)
        rows.append({"portfolio": name, "gamma": gm,
                     "gross_sharpe": sharpe(gross), "net_sharpe": sharpe(net),
                     "turnover": float(np.nanmean(tn))})
        if k == 0:
            res[name] = (gross, net, raw)

monthly = pd.DataFrame({
    "month": pd.to_datetime(months).strftime("%Y-%m-%d"),
    "ls_gross": res["spread"][0],
    "ls_net_19bp_scaled_weights": res["spread"][1],
    "ls_turnover_raw_scaled_weights": res["spread"][2],
    "tangency_gross": res["tangency"][0],
    "tangency_net_19bp_scaled_weights": res["tangency"][1],
})
import os
os.makedirs(OUT, exist_ok=True)
monthly.to_csv(OUT + "monthly.csv", index=False)
pd.DataFrame(rows).to_csv(OUT + "smoothing.csv", index=False)
