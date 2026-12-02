import numpy as np
import pandas as pd

IN = "/inputs/"
OUT = "/output/"
COST = 0.00189
GRID = [round(0.1 * k, 1) for k in range(10)]


def month_key(s):
    return pd.to_datetime(s).dt.to_period("M")


# ---------------- load ----------------
oos = pd.read_parquet(IN + "oos_predictions.parquet", columns=["cusip", "date", "actual", "expected"])
oos["m"] = month_key(oos["date"])
oos = oos[np.isfinite(oos["expected"]) & np.isfinite(oos["actual"])].copy()

gam = pd.read_parquet(IN + "gammas.parquet")
gam["m"] = pd.to_datetime(gam["refit_month"]).dt.to_period("M")
instruments_all = list(pd.unique(gam["instrument"]))
char_cols = [c for c in instruments_all if c != "const"]

panel = pd.read_parquet(IN + "prepared_panel.parquet", columns=["cusip", "date"] + char_cols)
panel["m"] = month_key(panel["date"])
panel = panel.drop(columns=["date"])

tf = pd.read_parquet(IN + "train_factors.parquet")
tf["m"] = month_key(tf["date"])
fcols = ["f1", "f2", "f3", "f4", "f5"]

months = sorted(oos["m"].unique())

merged = oos.merge(panel, on=["cusip", "m"], how="left")
merged = merged.sort_values(["m", "cusip"]).reset_index(drop=True)


# ---------------- target weights ----------------
def spread_weights(exp):
    n = len(exp)
    s = np.sort(exp)
    probs = (np.arange(1, n + 1) - 0.5) / n
    p80 = np.interp(0.8, probs, s)
    p20 = np.interp(0.2, probs, s)
    longm = exp >= p80
    shortm = exp <= p20
    w = np.zeros(n)
    if longm.sum() > 0:
        w[longm] = 1.0 / longm.sum()
    if shortm.sum() > 0:
        w[shortm] -= 1.0 / shortm.sum()
    return w


def tangency_q(train):
    X = train[fcols].to_numpy(float)
    T = X.shape[0]
    if T < 2:
        return None
    mu = X.mean(0)
    Xc = X - mu
    S = Xc.T @ Xc / (T - 1)
    try:
        if np.linalg.matrix_rank(S) < S.shape[0]:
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


books = {}  # month -> (cusips array, r array, w_spread, w_tang)
tf_groups = {k: g for k, g in tf.groupby("m")}
gam_groups = {k: g for k, g in gam.groupby("m")}

for m, g in merged.groupby("m", sort=True):
    cus = g["cusip"].to_numpy()
    r = g["actual"].to_numpy(float)
    exp = g["expected"].to_numpy(float)
    ws = spread_weights(exp)

    wt = np.full(len(g), np.nan)
    q = tangency_q(tf_groups[m]) if m in tf_groups else None
    if q is not None and m in gam_groups:
        gg = gam_groups[m]
        piv = gg.pivot_table(index="instrument", columns="factor", values="gamma", aggfunc="first")
        piv = piv.reindex(columns=[1, 2, 3, 4, 5])
        Z = np.empty((len(g), len(piv.index)))
        for j, ins in enumerate(piv.index):
            if ins == "const":
                Z[:, j] = 1.0
            else:
                Z[:, j] = np.nan_to_num(g[ins].to_numpy(float), nan=0.0)
        D = Z @ piv.to_numpy(float)
        A = D.T @ D
        try:
            if np.linalg.matrix_rank(A) < A.shape[0]:
                raise np.linalg.LinAlgError
            v = np.linalg.solve(A, q)
        except np.linalg.LinAlgError:
            v = np.linalg.pinv(A) @ q
        wt = D @ v  # = H' q
    books[m] = (cus, r, ws, wt)


# ---------------- smoothing / evaluation ----------------
def run(which, gamma):
    prev = None
    gross, raw, turn = [], [], []
    wlist = []
    for m in months:
        cus, r, ws, wt = books[m]
        target = ws if which == 0 else wt
        tgt = pd.Series(target, index=cus)
        if prev is None:
            w = tgt
        else:
            p = prev.reindex(cus).fillna(0.0)
            w = (1 - gamma) * tgt + gamma * p
        gross.append(float(np.sum(w.to_numpy() * r)))
        wlist.append(w)
        prev = w
    gross = np.array(gross)
    n = len(months)
    raw = np.full(n, np.nan)
    tov = np.full(n, np.nan)
    for t in range(n - 1):
        u, v = wlist[t], wlist[t + 1]
        idx = u.index.union(v.index)
        ua = u.reindex(idx).fillna(0.0).to_numpy()
        va = v.reindex(idx).fillna(0.0).to_numpy()
        rw = np.abs(va - ua).sum()
        raw[t] = rw
        den = np.abs(ua).sum()
        tov[t] = rw / den if den > 0 and np.isfinite(den) else np.nan
    net = gross - COST * raw
    return gross, net, raw, tov


def sharpes(gross, net):
    g = gross[np.isfinite(gross)]
    gs = np.nan
    if len(g) >= 2:
        sd = np.sqrt(np.mean((g - g.mean()) ** 2))
        if np.isfinite(sd) and sd > 0:
            gs = np.sqrt(12) * g.mean() / sd
    ok = np.isfinite(gross) & np.isfinite(net)
    ns = np.nan
    if ok.sum() >= 2:
        gg = gross[ok]
        sd = gg.std(ddof=1)
        if np.isfinite(sd) and sd > 0:
            ns = np.sqrt(12) * net[ok].mean() / sd
    return gs, ns


rows = []
monthly = None
for which, name in [(0, "spread"), (1, "tangency")]:
    for gma in GRID:
        gross, net, raw, tov = run(which, gma)
        gs, ns = sharpes(gross, net)
        tv = np.nanmean(tov) if np.isfinite(tov).any() else np.nan
        rows.append(dict(portfolio=name, gamma=gma, gross_sharpe=gs, net_sharpe=ns, turnover=tv))
        if gma == 0.0:
            if monthly is None:
                monthly = pd.DataFrame({"month": [p.to_timestamp(how="end").normalize().strftime("%Y-%m-%d")
                                                  for p in months]})
            if which == 0:
                monthly["ls_gross"] = gross
                monthly["ls_net_19bp_scaled_weights"] = net
                monthly["ls_turnover_raw_scaled_weights"] = raw
            else:
                monthly["tangency_gross"] = gross
                monthly["tangency_net_19bp_scaled_weights"] = net

import os
os.makedirs(OUT, exist_ok=True)
monthly.to_csv(OUT + "monthly.csv", index=False)
pd.DataFrame(rows).to_csv(OUT + "smoothing.csv", index=False)
