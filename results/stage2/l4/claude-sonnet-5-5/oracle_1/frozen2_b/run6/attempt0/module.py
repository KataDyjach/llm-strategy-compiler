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
fac = pd.read_parquet(IN + "factors_oos.parquet")
fac["m"] = month_key(fac["date"])
fac = fac.sort_values("m").set_index("m")
tr = pd.read_parquet(IN + "train_factors.parquet")
tr["m"] = month_key(tr["date"])
gm = pd.read_parquet(IN + "gammas.parquet")
gm["m"] = pd.to_datetime(gm["refit_month"]).dt.to_period("M")

instruments = [i for i in gm["instrument"].unique()]
chars = [i for i in instruments if i != "const"]
panel = pd.read_parquet(IN + "prepared_panel.parquet", columns=["cusip", "date", "r_dts"] + chars)
panel["m"] = month_key(panel["date"])

months = sorted(oos["m"].unique())
fcols = ["f1", "f2", "f3", "f4", "f5"]

oos_g = {m: g for m, g in oos.groupby("m")}
pan_g = {m: g for m, g in panel.groupby("m")}
tr_g = {m: g.sort_values("position") for m, g in tr.groupby("m")}
gm_g = {m: g for m, g in gm.groupby("m")}


# ---------------- spread targets ----------------
def spread_target(g):
    g = g.dropna(subset=["expected", "actual"])
    if len(g) == 0:
        return None, None
    e = g["expected"].values
    n = len(e)
    s = np.sort(e)
    p = (np.arange(1, n + 1) - 0.5) / n
    q80 = np.interp(0.8, p, s)
    q20 = np.interp(0.2, p, s)
    lg = e >= q80
    sh = e <= q20
    w = np.zeros(n)
    if lg.sum() > 0:
        w[lg] = 1.0 / lg.sum()
    if sh.sum() > 0:
        w[sh] -= 1.0 / sh.sum()
    idx = g["cusip"].values
    return pd.Series(w, index=idx), pd.Series(g["actual"].values, index=idx)


# ---------------- tangency weights ----------------
def tangency_q(m):
    g = tr_g.get(m)
    if g is None or len(g) < 2:
        return None
    X = g[fcols].values
    mu = X.mean(axis=0)
    S = np.cov(X, rowvar=False, ddof=1)
    try:
        if np.linalg.cond(S) > 1e13:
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


def build_tangency(mode):
    targets, rets, freal = {}, {}, {}
    for m in months:
        q = tangency_q(m)
        pg = pan_g.get(m)
        gg = gm_g.get(m)
        if pg is None or gg is None:
            targets[m] = None
            rets[m] = None
            continue
        if mode == "oos":
            og = oos_g[m].dropna(subset=["actual"])
            pg = pg[pg["cusip"].isin(set(og["cusip"]))]
        pg = pg.dropna(subset=["r_dts"])
        piv = gg.pivot(index="instrument", columns="factor", values="gamma")
        piv = piv.reindex(columns=[1, 2, 3, 4, 5])
        Z = np.column_stack([
            np.ones(len(pg)) if c == "const" else pg[c].fillna(0.0).values for c in instruments
        ])
        G = piv.reindex(instruments).values
        D = Z @ G
        A = D.T @ D
        try:
            if np.linalg.cond(A) > 1e13:
                raise np.linalg.LinAlgError
            H = np.linalg.solve(A, D.T)
        except np.linalg.LinAlgError:
            H = np.linalg.pinv(A) @ D.T
        r = pg["r_dts"].values
        freal[m] = H @ r
        idx = pg["cusip"].values
        rets[m] = pd.Series(r, index=idx)
        if q is None:
            targets[m] = None
        else:
            targets[m] = pd.Series(H.T @ q, index=idx)
    return targets, rets, freal


cand = {}
for mode in ["panel", "oos"]:
    cand[mode] = build_tangency(mode)


def mismatch(res):
    fr = res[2]
    tot = 0.0
    for m in months:
        if m in fr and m in fac.index:
            tot += np.abs(fr[m] - fac.loc[m, fcols].values.astype(float)).sum()
        else:
            tot += 1e3
    return tot


best = min(cand, key=lambda k: mismatch(cand[k]))
tan_targets, tan_rets, _ = cand[best]

sp_targets, sp_rets = {}, {}
for m in months:
    t, r = spread_target(oos_g[m])
    sp_targets[m] = t
    sp_rets[m] = r


# ---------------- smoothing / evaluation ----------------
def run(targets, rets, gamma):
    n = len(months)
    books = []
    gross = np.full(n, np.nan)
    prev = None
    for i, m in enumerate(months):
        t = targets[m]
        if t is None:
            books.append(None)
            prev = None
            continue
        if prev is None:
            b = t.copy()
        else:
            b = (1 - gamma) * t + gamma * prev.reindex(t.index).fillna(0.0)
        books.append(b)
        r = rets[m].reindex(b.index)
        gross[i] = float((b * r).sum(skipna=True))
        prev = b
    raw = np.full(n, np.nan)
    ratio = np.full(n, np.nan)
    for i in range(n - 1):
        u, v = books[i], books[i + 1]
        if u is None or v is None:
            continue
        uu, vv = u.align(v, join="outer", fill_value=0.0)
        rw = float(np.abs(vv.values - uu.values).sum())
        raw[i] = rw
        den = float(np.abs(u.values).sum())
        if den > 0:
            ratio[i] = rw / den
    net = gross - COST * raw
    return gross, net, raw, ratio


def sharpe_stats(gross, net, ratio):
    g = gross[np.isfinite(gross)]
    if len(g) >= 2:
        sd0 = g.std(ddof=0)
        gs = np.sqrt(12) * g.mean() / sd0 if sd0 > 0 and np.isfinite(sd0) else np.nan
    else:
        gs = np.nan
    mk = np.isfinite(gross) & np.isfinite(net)
    if mk.sum() >= 2:
        sd1 = gross[mk].std(ddof=1)
        ns = np.sqrt(12) * net[mk].mean() / sd1 if sd1 > 0 and np.isfinite(sd1) else np.nan
    else:
        ns = np.nan
    rt = ratio[np.isfinite(ratio)]
    to = rt.mean() if len(rt) else np.nan
    return gs, ns, to


rows = []
monthly = {}
for name, (tg, rt) in {"spread": (sp_targets, sp_rets), "tangency": (tan_targets, tan_rets)}.items():
    for gmv in GRID:
        gross, net, raw, ratio = run(tg, rt, gmv)
        gs, ns, to = sharpe_stats(gross, net, ratio)
        rows.append({"portfolio": name, "gamma": gmv, "gross_sharpe": gs, "net_sharpe": ns, "turnover": to})
        if gmv == 0.0:
            monthly[name] = (gross, net, raw)

mon = pd.DataFrame({
    "month": [m.to_timestamp(how="end").normalize().strftime("%Y-%m-%d") for m in months],
    "ls_gross": monthly["spread"][0],
    "ls_net_19bp_scaled_weights": monthly["spread"][1],
    "ls_turnover_raw_scaled_weights": monthly["spread"][2],
    "tangency_gross": monthly["tangency"][0],
    "tangency_net_19bp_scaled_weights": monthly["tangency"][1],
})
import os
os.makedirs(OUT, exist_ok=True)
mon.to_csv(OUT + "monthly.csv", index=False)
pd.DataFrame(rows).to_csv(OUT + "smoothing.csv", index=False)
