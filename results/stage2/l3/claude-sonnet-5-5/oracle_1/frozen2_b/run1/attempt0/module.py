import numpy as np
import pandas as pd
import os

CHARS = ["age","coupon","fce_val","bp","dte","mom6_eq","ep","mcap","eq_vol","firm_debt",
         "mom6_m","mom6_ind","mom6_rat","bk_lev","mkt_lev","turn_vol","op_lev","prof",
         "prof_chg","rating","d2d","bond_skew_m","mom6_spread","spread_to_d2d",
         "bond_vol_m","var_m","vix_beta","oas","spread_dur"]
INSTR = CHARS + ["const"]
K = 5
L = 30

df = pd.read_parquet("/inputs/prepared_panel.parquet",
                     columns=["cusip", "date"] + CHARS + ["r_dts", "r_exc", "scale_den"])
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df = df[np.isfinite(df["r_dts"].values)].copy()
df[CHARS] = df[CHARS].fillna(0.0)
df = df.sort_values(["date", "cusip"], kind="mergesort").reset_index(drop=True)

dates = np.sort(df["date"].unique())
T = len(dates)
Zs, ys, idxs = [], [], []
grp = df.groupby("date", sort=True).indices
X = df[CHARS].values.astype(float)
Y = df["r_dts"].values.astype(float)
for d in dates:
    ix = grp[d]
    Z = np.hstack([X[ix], np.ones((len(ix), 1))])
    Zs.append(Z)
    ys.append(Y[ix])
    idxs.append(ix)
ZtZ = np.stack([z.T @ z for z in Zs])
Zty = np.stack([z.T @ y for z, y in zip(Zs, ys)])
Ns = np.array([len(y) for y in ys], float)


def solve_f(G, ZtZ_, Zty_):
    M = np.einsum("lk,tlm,mj->tkj", G, ZtZ_, G)
    b = np.einsum("lk,tl->tk", G, Zty_)
    try:
        return np.linalg.solve(M, b[:, :, None])[:, :, 0].T  # K x T
    except np.linalg.LinAlgError:
        return np.stack([np.linalg.lstsq(M[i], b[i], rcond=None)[0] for i in range(len(M))], axis=1)


def solve_g(F, ZtZ_, Zty_):
    A = np.einsum("tab,tc,td->acbd", ZtZ_, F.T, F.T).reshape(L * K, L * K)
    b = np.einsum("tl,tk->lk", Zty_, F.T).reshape(L * K)
    try:
        g = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        g = np.linalg.lstsq(A, b, rcond=None)[0]
    return g.reshape(L, K)


def rotate(G, F):
    R = np.linalg.cholesky(G.T @ G).T  # upper
    Rinv = np.linalg.inv(R)
    M = R @ F @ F.T @ R.T
    U, S, Vt = np.linalg.svd(M)
    Gn = G @ Rinv @ U
    Fn = U.T @ R @ F
    neg = Fn.mean(axis=1) < 0
    Fn[neg, :] *= -1
    Gn[:, neg] *= -1
    return Gn, Fn


def als(ZtZ_, Zty_, G, F, maxiter):
    for _ in range(maxiter):
        Fn = solve_f(G, ZtZ_, Zty_)
        Gn = solve_g(Fn, ZtZ_, Zty_)
        Gn, Fn = rotate(Gn, Fn)
        delta = max(np.abs(Gn - G).max(), np.abs(Fn - F).max())
        G, F = Gn, Fn
        if delta <= 1e-4:
            break
    return G, F


def init_svd(ZtZ_, Zty_, N_):
    Q = (Zty_ / N_[:, None]).T  # L x T
    U, S, Vt = np.linalg.svd(Q, full_matrices=False)
    return U[:, :K].copy(), (S[:K, None] * Vt[:K, :])


os.makedirs("/output", exist_ok=True)

# ---------------- expanding-window out-of-sample ----------------
T0 = 36
G = F = None
oos_parts, fac_rows, train_rows, gam_rows = [], [], [], []
for t in range(T0, T):
    n = t  # training months 0..t-1
    zz, zy = ZtZ[:n], Zty[:n]
    if G is None:
        G0, F0 = init_svd(zz, zy, Ns[:n])
        mx = 2001
    else:
        G0 = G
        F0 = np.hstack([F, F.mean(axis=1, keepdims=True)])
        mx = 2001
    G, F = als(zz, zy, G0, F0, mx)
    # F has n columns here
    D = Zs[t] @ G
    fm = F.mean(axis=1)
    expected = D @ fm
    freal = np.linalg.lstsq(D, ys[t], rcond=None)[0]
    fitted = D @ freal
    ix = idxs[t]
    part = pd.DataFrame({
        "cusip": df["cusip"].values[ix],
        "date": df["date"].values[ix],
        "actual": ys[t],
        "fitted": fitted,
        "expected": expected,
        "r_exc": df["r_exc"].values[ix],
        "scale_den": df["scale_den"].values[ix],
    })
    oos_parts.append(part)
    fac_rows.append([dates[t]] + list(freal))
    tf = pd.DataFrame(F.T, columns=[f"f{i+1}" for i in range(K)])
    tf.insert(0, "position", np.arange(n))
    tf.insert(0, "date", dates[t])
    train_rows.append(tf)
    rm = pd.Timestamp(dates[t]).strftime("%Y-%m")
    gdf = pd.DataFrame({
        "refit_month": rm,
        "instrument": np.repeat(INSTR, K),
        "factor": np.tile(np.arange(1, K + 1), L),
        "gamma": G.reshape(-1),
    })
    gam_rows.append(gdf)
    # F for next warm start has n columns; next adds one column
    # (G, F carried)

pd.concat(oos_parts, ignore_index=True).to_parquet("/output/oos_predictions.parquet", index=False)
fo = pd.DataFrame(fac_rows, columns=["date"] + [f"f{i+1}" for i in range(K)])
fo["date"] = pd.to_datetime(fo["date"])
fo.to_parquet("/output/factors_oos.parquet", index=False)
pd.concat(train_rows, ignore_index=True).to_parquet("/output/train_factors.parquet", index=False)
pd.concat(gam_rows, ignore_index=True).to_parquet("/output/gammas.parquet", index=False)

# ---------------- full-sample fit ----------------
G0, F0 = init_svd(ZtZ, Zty, Ns)
Gf, Ff = als(ZtZ, Zty, G0, F0, 1001)
fit = np.empty(len(df))
for s in range(T):
    fit[idxs[s]] = Zs[s] @ Gf @ Ff[:, s]
pd.DataFrame({"cusip": df["cusip"].values, "date": df["date"].values,
              "actual": df["r_dts"].values, "fitted": fit}).to_parquet(
    "/output/in_sample_fit.parquet", index=False)
pd.DataFrame({
    "instrument": np.repeat(INSTR, K),
    "factor": np.tile(np.arange(1, K + 1), L),
    "gamma": Gf.reshape(-1),
}).to_parquet("/output/in_sample_gammas.parquet", index=False)
