import numpy as np
import pandas as pd
from pandas.tseries.offsets import MonthEnd

K = 5
CHARS = ["age", "coupon", "fce_val", "bp", "dte", "mom6_eq", "ep", "mcap", "eq_vol",
         "firm_debt", "mom6_m", "mom6_ind", "mom6_rat", "bk_lev", "mkt_lev", "turn_vol",
         "op_lev", "prof", "prof_chg", "rating", "d2d", "bond_skew_m", "mom6_spread",
         "spread_to_d2d", "bond_vol_m", "var_m", "vix_beta", "oas", "spread_dur"]
INSTR = CHARS + ["const"]
L = len(INSTR)
TOL = 1e-4
N_TRAIN0 = 36

# ---------------------------------------------------------------- data
cols = ["cusip", "date"] + CHARS + ["r_dts", "r_exc", "scale_den"]
df = pd.read_parquet("/inputs/prepared_panel.parquet", columns=cols)
df["date"] = (pd.to_datetime(df["date"]).astype("datetime64[ns]").dt.to_period("M")
              .dt.to_timestamp() + MonthEnd(0)).astype("datetime64[ns]")
df = df.dropna(subset=["r_dts"]).copy()
df[CHARS] = df[CHARS].fillna(0.0)
df = df.sort_values(["date", "cusip"], kind="mergesort").reset_index(drop=True)
df["const"] = 1.0

dates = np.sort(df["date"].unique())
T = len(dates)
Zs, ys, idxs = [], [], []
groups = df.groupby("date", sort=True).indices
for d in dates:
    ix = groups[d]
    idxs.append(ix)
    Zs.append(df[INSTR].values[ix])
    ys.append(df["r_dts"].values[ix])
ZtZ = np.stack([Z.T @ Z for Z in Zs])            # T x L x L
Zty = np.stack([Z.T @ y for Z, y in zip(Zs, ys)])  # T x L
Ns = np.array([len(y) for y in ys], float)


def init_svd(n):
    Q = np.stack([Zty[s] / Ns[s] for s in range(n)], axis=1)  # L x n
    U, S, Vt = np.linalg.svd(Q, full_matrices=False)
    return U[:, :K].copy(), (S[:K, None] * Vt[:K, :]).copy()


def est_factors(G, n):
    A = np.einsum("lk,slm,mj->skj", G, ZtZ[:n], G)
    b = np.einsum("lk,sl->sk", G, Zty[:n])
    try:
        F = np.linalg.solve(A, b[:, :, None])[:, :, 0]
    except np.linalg.LinAlgError:
        F = np.stack([np.linalg.lstsq(A[s], b[s], rcond=None)[0] for s in range(n)])
    return F.T  # K x n


def est_gamma(F, n):
    FF = np.einsum("ks,js->skj", F, F)  # n x K x K
    A = np.einsum("sab,skl->akbl", ZtZ[:n], FF).reshape(L * K, L * K)
    b = np.einsum("sl,ks->lk", Zty[:n], F).reshape(L * K)
    try:
        g = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        g = np.linalg.lstsq(A, b, rcond=None)[0]
    return g.reshape(L, K)


def rotate(G, F):
    R = np.linalg.cholesky(G.T @ G).T  # upper, R'R = G'G
    M = R @ F @ F.T @ R.T
    U, S, Vt = np.linalg.svd(M)
    order = np.argsort(-S, kind="stable")
    U = U[:, order]
    G2 = G @ np.linalg.solve(R, U)
    F2 = U.T @ R @ F
    neg = F2.mean(axis=1) < 0
    F2[neg, :] *= -1
    G2[:, neg] *= -1
    return G2, F2


def als(G, F, n, maxit):
    for _ in range(maxit):
        Fn = est_factors(G, n)
        Gn = est_gamma(Fn, n)
        Gn, Fn = rotate(Gn, Fn)
        delta = max(np.abs(Gn - G).max(), np.abs(Fn - F).max())
        G, F = Gn, Fn
        if delta <= TOL:
            break
    return G, F


# ---------------------------------------------------------------- expanding OOS
G0, F0 = init_svd(N_TRAIN0)
G, F = als(G0, F0, N_TRAIN0, 2001)

oos_parts, fac_rows, train_rows, gam_rows = [], [], [], []
for t in range(N_TRAIN0, T):
    if t > N_TRAIN0:
        Fstart = np.hstack([F, F.mean(axis=1, keepdims=True)])
        G, F = als(G, Fstart, t, 2001)
    # fit on months 0..t-1 (G,F) ; for t == N_TRAIN0 already fitted
    d = dates[t]
    ts = pd.Timestamp(d)
    Dt = Zs[t] @ G
    fmean = F.mean(axis=1)
    expected = Dt @ fmean
    freal = np.linalg.lstsq(Dt, ys[t], rcond=None)[0]
    fitted = Dt @ freal
    ix = idxs[t]
    part = pd.DataFrame({
        "cusip": df["cusip"].values[ix], "date": ts,
        "actual": ys[t], "fitted": fitted, "expected": expected,
        "r_exc": df["r_exc"].values[ix], "scale_den": df["scale_den"].values[ix]})
    oos_parts.append(part)
    fac_rows.append([ts] + list(freal))
    tf = pd.DataFrame(F.T, columns=[f"f{k+1}" for k in range(K)])
    tf.insert(0, "position", np.arange(F.shape[1]))
    tf.insert(0, "date", ts)
    train_rows.append(tf)
    gm = pd.DataFrame({
        "refit_month": ts.strftime("%Y-%m"),
        "instrument": np.repeat(INSTR, K),
        "factor": np.tile(np.arange(1, K + 1), L),
        "gamma": G.reshape(-1)})
    gam_rows.append(gm)

import os
os.makedirs("/output", exist_ok=True)
pd.concat(oos_parts, ignore_index=True).to_parquet("/output/oos_predictions.parquet", index=False)
pd.DataFrame(fac_rows, columns=["date"] + [f"f{k+1}" for k in range(K)]).to_parquet(
    "/output/factors_oos.parquet", index=False)
pd.concat(train_rows, ignore_index=True).to_parquet("/output/train_factors.parquet", index=False)
pd.concat(gam_rows, ignore_index=True).to_parquet("/output/gammas.parquet", index=False)

# ---------------------------------------------------------------- full sample
Gf0, Ff0 = init_svd(T)
Gf, Ff = als(Gf0, Ff0, T, 1001)
parts = []
for s in range(T):
    ix = idxs[s]
    parts.append(pd.DataFrame({
        "cusip": df["cusip"].values[ix], "date": pd.Timestamp(dates[s]),
        "actual": ys[s], "fitted": Zs[s] @ Gf @ Ff[:, s]}))
pd.concat(parts, ignore_index=True).to_parquet("/output/in_sample_fit.parquet", index=False)
pd.DataFrame({"instrument": np.repeat(INSTR, K),
              "factor": np.tile(np.arange(1, K + 1), L),
              "gamma": Gf.reshape(-1)}).to_parquet("/output/in_sample_gammas.parquet", index=False)
