import os
import numpy as np
import pandas as pd

K = 5
CHARS = ["age", "coupon", "fce_val", "bp", "dte", "mom6_eq", "ep", "mcap", "eq_vol",
         "firm_debt", "mom6_m", "mom6_ind", "mom6_rat", "bk_lev", "mkt_lev", "turn_vol",
         "op_lev", "prof", "prof_chg", "rating", "d2d", "bond_skew_m", "mom6_spread",
         "spread_to_d2d", "bond_vol_m", "var_m", "vix_beta", "oas", "spread_dur"]
INSTR = CHARS + ["const"]
L = len(INSTR)

os.makedirs("/output", exist_ok=True)
cols = ["cusip", "date"] + CHARS + ["r_dts", "r_exc", "scale_den"]
df = pd.read_parquet("/inputs/prepared_panel.parquet", columns=cols)
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df = df[df["r_dts"].notna()].copy()
df[CHARS] = df[CHARS].fillna(0.0)
df = df.sort_values(["date", "cusip"], kind="mergesort").reset_index(drop=True)

dates = np.array(sorted(df["date"].unique()))
T = len(dates)
Zfull = np.column_stack([df[CHARS].to_numpy(float), np.ones(len(df))])
yfull = df["r_dts"].to_numpy(float)
dvals = df["date"].to_numpy()
bounds = np.searchsorted(dvals, dates, side="left")
bounds = list(bounds) + [len(df)]
Zs = [Zfull[bounds[i]:bounds[i + 1]] for i in range(T)]
ys = [yfull[bounds[i]:bounds[i + 1]] for i in range(T)]
ZtZ = np.array([z.T @ z for z in Zs])
Zty = np.array([z.T @ y for z, y in zip(Zs, ys)])
Ns = np.array([len(y) for y in ys], dtype=float)


def solve_factors(G, idx):
    A = np.einsum("lk,slm,mj->skj", G, ZtZ[idx], G, optimize=True)
    b = np.einsum("lk,sl->sk", G, Zty[idx], optimize=True)
    try:
        f = np.linalg.solve(A, b[..., None])[..., 0]
    except np.linalg.LinAlgError:
        f = np.einsum("skj,sj->sk", np.linalg.pinv(A), b)
    return f.T  # K x T


def solve_gamma(F, idx, G_old):
    f = F.T
    A = np.einsum("slm,sk,sj->lkmj", ZtZ[idx], f, f, optimize=True).reshape(L * K, L * K)
    b = np.einsum("sl,sk->lk", Zty[idx], f, optimize=True).reshape(L * K)
    try:
        g = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        g = np.linalg.lstsq(A, b, rcond=None)[0]
    return g.reshape(L, K)


def rotate(G, F):
    R = np.linalg.cholesky(G.T @ G).T
    M = R @ F @ F.T @ R.T
    U, _, _ = np.linalg.svd(M)
    G2 = G @ np.linalg.solve(R, U)
    F2 = U.T @ R @ F
    neg = F2.mean(axis=1) < 0
    F2[neg, :] *= -1
    G2[:, neg] *= -1
    return G2, F2


def als(idx, G, F, maxit, tol=1e-4):
    for _ in range(maxit):
        Fn = solve_factors(G, idx)
        Gn = solve_gamma(Fn, idx, G)
        Gn, Fn = rotate(Gn, Fn)
        delta = max(np.abs(Gn - G).max(), np.abs(Fn - F).max())
        G, F = Gn, Fn
        if delta <= tol:
            break
    return G, F


def init_svd(idx):
    Q = (Zty[idx] / Ns[idx][:, None]).T  # L x T
    U, S, Vt = np.linalg.svd(Q, full_matrices=False)
    return U[:, :K].copy(), S[:K, None] * Vt[:K, :]


# ---------------- expanding out-of-sample ----------------
first_fc = int(np.searchsorted(dates, np.datetime64("2006-08-31")))
n0 = first_fc  # training months before first forecast
oos_parts, fac_rows, train_rows, gam_rows = [], [], [], []
G = F = None
for t in range(first_fc, T):
    idx = np.arange(t)
    if G is None:
        G0, F0 = init_svd(idx)
    else:
        G0 = G
        F0 = np.column_stack([F, F.mean(axis=1)])
    G, F = als(idx, G0, F0, 2001)

    Zt, yt = Zs[t], ys[t]
    D = Zt @ G
    expected = D @ F.mean(axis=1)
    freal = np.linalg.lstsq(D, yt, rcond=None)[0]
    fitted = D @ freal
    sl = slice(bounds[t], bounds[t + 1])
    part = pd.DataFrame({
        "cusip": df["cusip"].values[sl], "date": dates[t],
        "actual": yt, "fitted": fitted, "expected": expected,
        "r_exc": df["r_exc"].values[sl], "scale_den": df["scale_den"].values[sl]})
    oos_parts.append(part)
    fac_rows.append([dates[t]] + list(freal))
    tf = pd.DataFrame(F.T, columns=[f"f{k+1}" for k in range(K)])
    tf.insert(0, "position", np.arange(t))
    tf.insert(0, "date", dates[t])
    train_rows.append(tf)
    ym = pd.Timestamp(dates[t]).strftime("%Y-%m")
    gam_rows.append(pd.DataFrame({
        "refit_month": ym,
        "instrument": np.repeat(INSTR, K),
        "factor": np.tile(np.arange(1, K + 1), L),
        "gamma": G.reshape(-1)}))

pd.concat(oos_parts, ignore_index=True).to_parquet("/output/oos_predictions.parquet", index=False)
pd.DataFrame(fac_rows, columns=["date"] + [f"f{k+1}" for k in range(K)]).to_parquet(
    "/output/factors_oos.parquet", index=False)
pd.concat(train_rows, ignore_index=True).to_parquet("/output/train_factors.parquet", index=False)
pd.concat(gam_rows, ignore_index=True).to_parquet("/output/gammas.parquet", index=False)

# ---------------- full-sample fit ----------------
idx = np.arange(T)
G0, F0 = init_svd(idx)
Gf, Ff = als(idx, G0, F0, 1001)
fit = np.concatenate([Zs[s] @ Gf @ Ff[:, s] for s in range(T)])
pd.DataFrame({"cusip": df["cusip"].values, "date": df["date"].values,
              "actual": yfull, "fitted": fit}).to_parquet("/output/in_sample_fit.parquet", index=False)
pd.DataFrame({"instrument": np.repeat(INSTR, K),
              "factor": np.tile(np.arange(1, K + 1), L),
              "gamma": Gf.reshape(-1)}).to_parquet("/output/in_sample_gammas.parquet", index=False)
