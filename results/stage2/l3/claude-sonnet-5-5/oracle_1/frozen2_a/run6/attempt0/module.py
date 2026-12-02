import numpy as np
import pandas as pd

K = 5
CHARS = ["age","coupon","fce_val","bp","dte","mom6_eq","ep","mcap","eq_vol","firm_debt",
         "mom6_m","mom6_ind","mom6_rat","bk_lev","mkt_lev","turn_vol","op_lev","prof",
         "prof_chg","rating","d2d","bond_skew_m","mom6_spread","spread_to_d2d",
         "bond_vol_m","var_m","vix_beta","oas","spread_dur"]
INSTR = CHARS + ["const"]
L = len(INSTR)

df = pd.read_parquet("/inputs/prepared_panel.parquet")
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df["date"] = df["date"] + pd.offsets.MonthEnd(0)
df = df.dropna(subset=["r_dts"]).copy()
df[CHARS] = df[CHARS].fillna(0.0)
df = df.sort_values(["date", "cusip"]).reset_index(drop=True)

months = np.array(sorted(df["date"].unique()))
T_all = len(months)
Zs, ys, idx = [], [], []
grp = df.groupby("date").indices
Xall = df[CHARS].to_numpy(float)
yall = df["r_dts"].to_numpy(float)
for m in months:
    ii = grp[m]
    Z = np.hstack([Xall[ii], np.ones((len(ii), 1))])
    Zs.append(Z); ys.append(yall[ii]); idx.append(ii)
ZtZ = np.array([Z.T @ Z for Z in Zs])
Zty = np.array([Z.T @ y for Z, y in zip(Zs, ys)])


def normalize(G, F):
    Q, R = np.linalg.qr(G)
    F2 = F @ R.T
    S = F2.T @ F2 / len(F2)
    w, V = np.linalg.eigh(S)
    o = np.argsort(-w)
    V = V[:, o]
    G2 = Q @ V
    F3 = F2 @ V
    sg = np.where(F3.mean(0) < 0, -1.0, 1.0)
    return G2 * sg, F3 * sg


def solve_F(G, A, b):
    W = np.einsum("lk,slm,mj->skj", G, A, G)
    r = np.einsum("lk,sl->sk", G, b)
    return np.linalg.solve(W, r[:, :, None])[:, :, 0]


def fit(ts, G0=None, tol=1e-9, maxit=3000):
    A = ZtZ[ts]; b = Zty[ts]
    if G0 is None:
        M = b.T @ b
        w, V = np.linalg.eigh(M)
        G0 = V[:, np.argsort(-w)[:K]]
    G = G0
    F = solve_F(G, A, b)
    G, F = normalize(G, F)
    for it in range(maxit):
        # Gamma step
        N = np.einsum("sab,sk,sj->akbj", A, F, F).reshape(L * K, L * K)
        r = np.einsum("sl,sk->lk", b, F).reshape(-1)
        Gn = np.linalg.solve(N, r).reshape(L, K)
        Fn = solve_F(Gn, A, b)
        Gn, Fn = normalize(Gn, Fn)
        d = np.max(np.abs(Gn - G))
        G, F = Gn, Fn
        if d < tol:
            break
    F = solve_F(G, A, b)
    G, F = normalize(G, F)
    return G, F


T0 = 36
oos_rows, fac_rows, tr_rows, gam_rows = [], [], [], []
G_prev = None
for t in range(T0, T_all):
    ts = np.arange(0, t)
    G, F = fit(ts, G_prev)
    G_prev = G
    mfac = F.mean(0)
    D = Zs[t] @ G
    f_real = np.linalg.lstsq(D, ys[t], rcond=None)[0]
    fitted = D @ f_real
    expected = D @ mfac
    sub = df.iloc[idx[t]]
    oos_rows.append(pd.DataFrame({
        "cusip": sub["cusip"].values, "date": sub["date"].values,
        "actual": ys[t], "fitted": fitted, "expected": expected,
        "r_exc": sub["r_exc"].values, "scale_den": sub["scale_den"].values}))
    fac_rows.append(pd.DataFrame([[months[t], *f_real]], columns=["date"] + [f"f{k+1}" for k in range(K)]))
    tf = pd.DataFrame(F, columns=[f"f{k+1}" for k in range(K)])
    tf.insert(0, "position", np.arange(len(F)))
    tf.insert(0, "date", months[t])
    tr_rows.append(tf)
    rm = pd.Timestamp(months[t]).strftime("%Y-%m")
    gam_rows.append(pd.DataFrame({
        "refit_month": rm,
        "instrument": np.repeat(INSTR, K),
        "factor": np.tile(np.arange(1, K + 1), L),
        "gamma": G.reshape(-1)}))

import os
os.makedirs("/output", exist_ok=True)
pd.concat(oos_rows, ignore_index=True).to_parquet("/output/oos_predictions.parquet", index=False)
pd.concat(fac_rows, ignore_index=True).to_parquet("/output/factors_oos.parquet", index=False)
pd.concat(tr_rows, ignore_index=True).to_parquet("/output/train_factors.parquet", index=False)
pd.concat(gam_rows, ignore_index=True).to_parquet("/output/gammas.parquet", index=False)

# in-sample
G, F = fit(np.arange(T_all), G_prev)
ins = []
for t in range(T_all):
    sub = df.iloc[idx[t]]
    ins.append(pd.DataFrame({"cusip": sub["cusip"].values, "date": sub["date"].values,
                             "actual": ys[t], "fitted": (Zs[t] @ G) @ F[t]}))
pd.concat(ins, ignore_index=True).to_parquet("/output/in_sample_fit.parquet", index=False)
pd.DataFrame({"instrument": np.repeat(INSTR, K),
              "factor": np.tile(np.arange(1, K + 1), L),
              "gamma": G.reshape(-1)}).to_parquet("/output/in_sample_gammas.parquet", index=False)
