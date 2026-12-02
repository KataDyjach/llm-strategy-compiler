import numpy as np
import pandas as pd

IN = "/inputs/"
OUT = "/output/"
COST = 0.00189

oos = pd.read_parquet(IN + "oos_predictions.parquet", columns=["cusip", "date", "actual", "expected"])
fo = pd.read_parquet(IN + "factors_oos.parquet", columns=["date"])
tf = pd.read_parquet(IN + "train_factors.parquet")
gm = pd.read_parquet(IN + "gammas.parquet")
panel_cols_all = ["age", "coupon", "fce_val", "bp", "dte", "mom6_eq", "ep", "mcap", "eq_vol", "firm_debt",
                  "mom6_m", "mom6_ind", "mom6_rat", "bk_lev", "mkt_lev", "turn_vol", "op_lev", "prof",
                  "prof_chg", "rating", "d2d", "bond_skew_m", "mom6_spread", "spread_to_d2d",
                  "bond_vol_m", "var_m", "vix_beta", "oas", "spread_dur"]
panel = pd.read_parquet(IN + "prepared_panel.parquet", columns=["cusip", "date"] + panel_cols_all)


def mkey(s):
    return pd.to_datetime(s).dt.to_period("M")


oos["m"] = mkey(oos["date"])
panel["m"] = mkey(panel["date"])
tf["m"] = mkey(tf["date"])
gm["m"] = mkey(gm["refit_month"])
oos = oos.drop_duplicates(["cusip", "m"])
panel = panel.drop_duplicates(["cusip", "m"])

instruments = [c for c in gm["instrument"].unique()]
chars = [c for c in instruments if c != "const"]
has_const = "const" in instruments
fcols = ["f1", "f2", "f3", "f4", "f5"]

months = sorted(oos["m"].unique())
panel_g = {k: v for k, v in panel.groupby("m")}
oos_g = {k: v for k, v in oos.groupby("m")}
tf_g = {k: v for k, v in tf.groupby("m")}
gm_g = {k: v for k, v in gm.groupby("m")}

spread_targets = []  # list of Series (index cusip) target weights
tang_targets = []
rets = []  # Series r_dts by cusip

for m in months:
    o = oos_g[m].merge(panel_g[m][["cusip"] + chars], on="cusip", how="inner")
    o = o.dropna(subset=["actual", "expected"])
    o = o.reset_index(drop=True)
    idx = pd.Index(o["cusip"])
    r = pd.Series(o["actual"].values, index=idx)
    e = o["expected"].values
    hi = np.quantile(e, 0.8)
    lo = np.quantile(e, 0.2)
    long = e >= hi
    short = e <= lo
    w = np.zeros(len(o))
    w[long] = 1.0 / long.sum()
    w[short] = -1.0 / short.sum()
    spread_targets.append(pd.Series(w, index=idx))

    # tangency
    F = tf_g[m].sort_values("position")[fcols].values
    mu = F.mean(axis=0)
    S = np.cov(F, rowvar=False, ddof=1)
    x = np.linalg.solve(S, mu)
    x = x * 0.01 / np.sqrt(x @ S @ x)
    # gamma matrix
    g = gm_g[m]
    G = g.pivot_table(index="instrument", columns="factor", values="gamma")
    Z = o[chars].fillna(0.0).values
    Gc = G.loc[chars].values
    D = Z @ Gc
    if has_const:
        D = D + G.loc["const"].values[None, :]
    DtD = D.T @ D
    wt = D @ np.linalg.solve(DtD, x)  # H' q
    tang_targets.append(pd.Series(wt, index=idx))
    rets.append(r)


def run(targets, gamma):
    prev = None
    gross, raw, turn = [], [], []
    for tgt, r in zip(targets, rets):
        if prev is None:
            w = tgt.copy()
            raw.append(np.nan)
            turn.append(np.nan)
        else:
            pa = prev.reindex(tgt.index).fillna(0.0)
            w = (1 - gamma) * tgt + gamma * pa
            d = w.sub(prev, fill_value=0.0).abs().sum()
            raw.append(d)
            turn.append(d / prev.abs().sum())
        gross.append(float((w * r.reindex(w.index)).sum()))
        prev = w
    gross = np.array(gross)
    raw = np.array(raw)
    net = gross - COST * raw
    return gross, net, raw, np.array(turn)


def sharpe(x):
    x = x[~np.isnan(x)]
    return x.mean() / x.std(ddof=1) * np.sqrt(12)


sg, sn, sraw, sturn = run(spread_targets, 0.0)
tg, tn, traw, tturn = run(tang_targets, 0.0)
monthly = pd.DataFrame({
    "month": [p.to_timestamp(how="end").normalize().strftime("%Y-%m-%d") for p in months],
    "ls_gross": sg,
    "ls_net_19bp_scaled_weights": sn,
    "ls_turnover_raw_scaled_weights": sraw,
    "tangency_gross": tg,
    "tangency_net_19bp_scaled_weights": tn,
})
import os
os.makedirs(OUT, exist_ok=True)
monthly.to_csv(OUT + "monthly.csv", index=False)

rows = []
for name, tg_ in (("spread", spread_targets), ("tangency", tang_targets)):
    for gamma in [round(0.1 * k, 1) for k in range(10)]:
        gr, ne, rw, tu = run(tg_, gamma)
        rows.append({"portfolio": name, "gamma": gamma, "gross_sharpe": sharpe(gr),
                     "net_sharpe": sharpe(ne), "turnover": np.nanmean(tu)})
pd.DataFrame(rows).to_csv(OUT + "smoothing.csv", index=False)
