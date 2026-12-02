import numpy as np
import pandas as pd

CHARS = ["age","coupon","fce_val","bp","dte","mom6_eq","ep","mcap","eq_vol","firm_debt",
         "mom6_m","mom6_ind","mom6_rat","bk_lev","mkt_lev","turn_vol","op_lev","prof",
         "prof_chg","rating","d2d","bond_skew_m","mom6_spread","spread_to_d2d",
         "bond_vol_m","var_m","vix_beta","oas","spread_dur"]
INSTR = CHARS + ["const"]
K = 5
P = 30

cols = ["cusip", "date"] + CHARS + ["r_dts", "r_exc", "scale_den"]
df = pd.read_parquet("/inputs/prepared_panel.parquet", columns=cols)
df["date"] = pd.to_datetime(df["date"]).values.astype("datetime64[ns]")
df["date"] = (pd.to_datetime(df["date"]) + pd.offsets.MonthEnd(0)).astype("datetime64[ns]")
df = df.dropna(subset=CHARS + ["r_dts"]).sort_values(["date", "cusip"]).reset_index(drop=True)
df["const"] = 1.0

dates = sorted(df["date"].unique())
T = len(dates)
Zs, ys, idxs = [], [], []
for d in dates:
    ii = np.where(df["date"].values == d)[0]
    idxs.append(ii)
Xall = df[INSTR].to_numpy(float)
yall = df["r_dts"].to_numpy(float)
for ii in idxs:
    Zs.append(Xall[ii]); ys.append(yall[ii])
ZZ = np.array([z.T @ z for z in Zs])
Zy = np.array([z.T @ y for z, y in zip(Zs, ys)])


def normalize(G, F):
    # G: P x K, F: n x K
    Q, R = np.linalg.qr(G)
    Ft = F @ R.T
    M = Ft.T @ Ft / len(Ft)
    w, V = np.linalg.eigh(M)
    o = np.argsort(-w)
    V = V[:, o]
    G2 = Q @ V
    F2 = Ft @ V
    sgn = np.where(F2.mean(0) < 0, -1.0, 1.0)
    return G2 * sgn, F2 * sgn


def factors_given(G, ZZm, Zym):
    A = np.einsum("ik,sij,jl->skl", G, ZZm, G, optimize=True)
    b = Zym @ G
    return np.linalg.solve(A + 1e-12 * np.eye(K), b[:, :, None])[:, :, 0]


def fit(ZZm, Zym, G0=None, tol=1e-10, maxit=5000):
    if G0 is None:
        S = Zym.T @ Zym
        w, V = np.linalg.eigh(S)
        G = V[:, np.argsort(-w)[:K]]
    else:
        G = G0
    F = factors_given(G, ZZm, Zym)
    G, F = normalize(G, F)
    for it in range(maxit):
        FF = np.einsum("sk,sl->skl", F, F)
        A = np.einsum("sij,skl->ikjl", ZZm, FF, optimize=True).reshape(P * K, P * K)
        b = np.einsum("si,sk->ik", Zym, F).reshape(-1)
        g = np.linalg.solve(A + 1e-12 * np.eye(P * K), b).reshape(P, K)
        F = factors_given(g, ZZm, Zym)
        Gn, Fn = normalize(g, F)
        diff = np.abs(Gn @ Gn.T - G @ G.T).max()
        G, F = Gn, Fn
        if diff < tol:
            break
    return G, F


def gam_df(G, extra):
    rows = []
    for i, nm in enumerate(INSTR):
        for k in range(K):
            r = dict(extra)
            r.update(instrument=nm, factor=k + 1, gamma=G[i, k])
            rows.append(r)
    return pd.DataFrame(rows)


# ---------- rolling OOS ----------
first_fc = pd.Timestamp("2006-08-31")
start = pd.Timestamp("2003-08-31")
dates_ts = [pd.Timestamp(d) for d in dates]
assert dates_ts[0] >= start
fc_idx = [i for i, d in enumerate(dates_ts) if first_fc <= d <= pd.Timestamp("2020-09-30")]

oos_parts, fac_rows, train_parts, gam_parts = [], [], [], []
G_prev = None
for t in fc_idx:
    tr = [i for i in range(t) if dates_ts[i] >= start]
    G, F = fit(ZZ[tr], Zy[tr], G_prev)
    G_prev = G
    fbar = F.mean(0)
    Z = Zs[t]; y = ys[t]
    D = Z @ G
    fr = np.linalg.lstsq(D, y, rcond=None)[0]
    ii = idxs[t]
    part = pd.DataFrame({
        "cusip": df["cusip"].values[ii],
        "date": dates_ts[t],
        "actual": y,
        "fitted": D @ fr,
        "expected": D @ fbar,
        "r_exc": df["r_exc"].values[ii],
        "scale_den": df["scale_den"].values[ii],
    })
    oos_parts.append(part)
    fac_rows.append([dates_ts[t]] + list(fr))
    tf = pd.DataFrame(F, columns=[f"f{k+1}" for k in range(K)])
    tf.insert(0, "position", np.arange(len(F)))
    tf.insert(0, "date", dates_ts[t])
    train_parts.append(tf)
    gam_parts.append(gam_df(G, {"refit_month": dates_ts[t].strftime("%Y-%m")}))

import os
os.makedirs("/output", exist_ok=True)
oos = pd.concat(oos_parts, ignore_index=True)
oos["date"] = oos["date"].astype("datetime64[ns]")
oos.to_parquet("/output/oos_predictions.parquet", index=False)
fo = pd.DataFrame(fac_rows, columns=["date"] + [f"f{k+1}" for k in range(K)])
fo["date"] = fo["date"].astype("datetime64[ns]")
fo.to_parquet("/output/factors_oos.parquet", index=False)
tfa = pd.concat(train_parts, ignore_index=True)
tfa["date"] = tfa["date"].astype("datetime64[ns]")
tfa.to_parquet("/output/train_factors.parquet", index=False)
g = pd.concat(gam_parts, ignore_index=True)
g[["refit_month", "instrument", "factor", "gamma"]].to_parquet("/output/gammas.parquet", index=False)

# ---------- in-sample ----------
G, F = fit(ZZ, Zy, None)
fitted = np.empty(len(df))
for s, ii in enumerate(idxs):
    fitted[ii] = Zs[s] @ G @ F[s]
ins = pd.DataFrame({"cusip": df["cusip"].values, "date": df["date"].values,
                    "actual": yall, "fitted": fitted})
ins.to_parquet("/output/in_sample_fit.parquet", index=False)
gam_df(G, {})[["instrument", "factor", "gamma"]].to_parquet("/output/in_sample_gammas.parquet", index=False)
