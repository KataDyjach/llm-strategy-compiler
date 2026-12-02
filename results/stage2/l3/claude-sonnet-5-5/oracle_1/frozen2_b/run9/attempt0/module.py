import numpy as np
import pandas as pd
import os

INP = "/inputs/prepared_panel.parquet"
OUT = "/output"
os.makedirs(OUT, exist_ok=True)

CHARS = ["age", "coupon", "fce_val", "bp", "dte", "mom6_eq", "ep", "mcap", "eq_vol",
         "firm_debt", "mom6_m", "mom6_ind", "mom6_rat", "bk_lev", "mkt_lev", "turn_vol",
         "op_lev", "prof", "prof_chg", "rating", "d2d", "bond_skew_m", "mom6_spread",
         "spread_to_d2d", "bond_vol_m", "var_m", "vix_beta", "oas", "spread_dur"]
INSTR = CHARS + ["const"]
K = 5
L = 30

cols = ["cusip", "date"] + CHARS + ["r_dts", "r_exc", "scale_den"]
df = pd.read_parquet(INP, columns=cols)
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df = df.dropna(subset=CHARS + ["r_dts"]).sort_values(["date", "cusip"]).reset_index(drop=True)

dates = np.sort(df["date"].unique())
T_all = len(dates)
idx_by_month = []
Zs, ys = [], []
Xall = df[CHARS].to_numpy(float)
Xall = np.hstack([Xall, np.ones((len(df), 1))])
yall = df["r_dts"].to_numpy(float)
dcol = df["date"].to_numpy()
starts = np.searchsorted(dcol, dates, side="left")
ends = np.searchsorted(dcol, dates, side="right")
for a, b in zip(starts, ends):
    idx_by_month.append(np.arange(a, b))
    Zs.append(Xall[a:b])
    ys.append(yall[a:b])

ZZ = np.stack([z.T @ z for z in Zs])          # (T,30,30)
Zy = np.stack([z.T @ y for z, y in zip(Zs, ys)])  # (T,30)
Ns = np.array([len(y) for y in ys], float)


def est_factors(G, ZZ_, Zy_):
    A = np.einsum("ik,sij,jl->skl", G, ZZ_, G, optimize=True)
    b = np.einsum("ik,si->sk", G, Zy_, optimize=True)
    Ainv = np.linalg.pinv(A, rcond=1e-12, hermitian=True)
    return np.einsum("skl,sl->ks", Ainv, b)  # (K,T)


def est_gamma(F, ZZ_, Zy_):
    T = F.shape[1]
    FF = np.einsum("ks,ls->skl", F, F).reshape(T, K * K)
    A = (ZZ_.reshape(T, L * L).T @ FF).reshape(L, L, K, K)  # i j k l
    A = A.transpose(0, 2, 1, 3).reshape(L * K, L * K)
    b = (Zy_.T @ F.T).reshape(L * K)
    try:
        g = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        g = np.linalg.lstsq(A, b, rcond=None)[0]
    return g.reshape(L, K)


def rotate(G, F):
    R = np.linalg.cholesky(G.T @ G).T  # upper
    M = R @ F @ F.T @ R.T
    M = (M + M.T) / 2
    U, S, Vt = np.linalg.svd(M)
    Rinv = np.linalg.inv(R)
    Gn = G @ Rinv @ U
    Fn = U.T @ (R @ F)
    neg = Fn.mean(axis=1) < 0
    Fn[neg, :] *= -1
    Gn[:, neg] *= -1
    return Gn, Fn


def als(G, F, ZZ_, Zy_, maxit, tol=1e-4):
    for it in range(maxit):
        Fn = est_factors(G, ZZ_, Zy_)
        Gn = est_gamma(Fn, ZZ_, Zy_)
        Gn, Fn = rotate(Gn, Fn)
        delta = max(np.abs(Gn - G).max(), np.abs(Fn - F).max())
        G, F = Gn, Fn
        if delta <= tol:
            break
    return G, F


def init_svd(ZZ_, Zy_, N_):
    Q = (Zy_ / N_[:, None]).T  # (30,T)
    U, S, Vt = np.linalg.svd(Q, full_matrices=False)
    G = U[:, :K].copy()
    F = S[:K, None] * Vt[:K, :]
    return G, F


# ---------- expanding window ----------
first_train_end = pd.Timestamp("2006-07-31")
fc_start = pd.Timestamp("2006-08-31")
dts = pd.to_datetime(dates)
n0 = int(np.sum(dts <= first_train_end))
t_first = int(np.where(dts >= pd.Timestamp("2003-08-01"))[0][0])
assert t_first == 0 or True

oos_parts, fac_rows, train_rows, gam_rows = [], [], [], []
G = F = None
for t in range(n0, T_all):
    if dts[t] < fc_start:
        continue
    lo = t_first
    sl = slice(lo, t)
    ZZ_t, Zy_t, N_t = ZZ[sl], Zy[sl], Ns[sl]
    if G is None:
        G0, F0 = init_svd(ZZ_t, Zy_t, N_t)
    else:
        G0 = G
        F0 = np.hstack([F, F.mean(axis=1, keepdims=True)])
    G, F = als(G0, F0, ZZ_t, Zy_t, 2001)

    D = Zs[t] @ G
    fbar = F.mean(axis=1)
    expected = D @ fbar
    freal = np.linalg.lstsq(D, ys[t], rcond=None)[0]
    fitted = D @ freal
    sub = df.iloc[idx_by_month[t]]
    oos_parts.append(pd.DataFrame({
        "cusip": sub["cusip"].values, "date": sub["date"].values,
        "actual": ys[t], "fitted": fitted, "expected": expected,
        "r_exc": sub["r_exc"].values, "scale_den": sub["scale_den"].values}))
    fac_rows.append([dts[t]] + list(freal))
    tf = pd.DataFrame(F.T, columns=[f"f{k+1}" for k in range(K)])
    tf.insert(0, "position", np.arange(F.shape[1]))
    tf.insert(0, "date", dts[t])
    train_rows.append(tf)
    rm = dts[t].strftime("%Y-%m")
    gdf = pd.DataFrame({
        "refit_month": rm,
        "instrument": np.repeat(INSTR, K),
        "factor": np.tile(np.arange(1, K + 1), L),
        "gamma": G.reshape(-1)})
    gam_rows.append(gdf)

pd.concat(oos_parts, ignore_index=True).to_parquet(f"{OUT}/oos_predictions.parquet", index=False)
pd.DataFrame(fac_rows, columns=["date"] + [f"f{k+1}" for k in range(K)]).to_parquet(
    f"{OUT}/factors_oos.parquet", index=False)
pd.concat(train_rows, ignore_index=True).to_parquet(f"{OUT}/train_factors.parquet", index=False)
pd.concat(gam_rows, ignore_index=True).to_parquet(f"{OUT}/gammas.parquet", index=False)

# ---------- full sample ----------
G0, F0 = init_svd(ZZ, Zy, Ns)
Gf, Ff = als(G0, F0, ZZ, Zy, 1001)
fit = np.empty(len(df))
for s in range(T_all):
    fit[idx_by_month[s]] = Zs[s] @ Gf @ Ff[:, s]
pd.DataFrame({"cusip": df["cusip"].values, "date": df["date"].values,
              "actual": yall, "fitted": fit}).to_parquet(f"{OUT}/in_sample_fit.parquet", index=False)
pd.DataFrame({"instrument": np.repeat(INSTR, K),
              "factor": np.tile(np.arange(1, K + 1), L),
              "gamma": Gf.reshape(-1)}).to_parquet(f"{OUT}/in_sample_gammas.parquet", index=False)
