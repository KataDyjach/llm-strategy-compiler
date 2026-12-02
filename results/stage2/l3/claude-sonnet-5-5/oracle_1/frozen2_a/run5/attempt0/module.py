import numpy as np
import pandas as pd
import os

CH = ["age","coupon","fce_val","bp","dte","mom6_eq","ep","mcap","eq_vol","firm_debt",
      "mom6_m","mom6_ind","mom6_rat","bk_lev","mkt_lev","turn_vol","op_lev","prof",
      "prof_chg","rating","d2d","bond_skew_m","mom6_spread","spread_to_d2d",
      "bond_vol_m","var_m","vix_beta","oas","spread_dur"]
INST = CH + ["const"]
K = 5

cols = ["cusip", "date"] + CH + ["r_dts", "r_exc", "scale_den"]
df = pd.read_parquet("/inputs/prepared_panel.parquet", columns=cols)
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df = df.dropna(subset=["r_dts"]).copy()
df[CH] = df[CH].fillna(0.0)
df = df.sort_values(["date", "cusip"]).reset_index(drop=True)

dates = np.array(sorted(df["date"].unique()))
Zs, ys, idx = [], [], []
Zall = np.column_stack([df[CH].to_numpy(float), np.ones(len(df))])
yall = df["r_dts"].to_numpy(float)
dvals = df["date"].to_numpy()
for d in dates:
    ii = np.where(dvals == d)[0]
    idx.append(ii)
    Zs.append(Zall[ii])
    ys.append(yall[ii])
ZtZ = np.array([Z.T @ Z for Z in Zs])      # T,30,30
Zty = np.array([Z.T @ y for Z, y in zip(Zs, ys)])  # T,30


def normalize(G, F):
    # G: 30xK, F: KxT
    Q, R = np.linalg.qr(G)
    Ft = R @ F
    T = Ft.shape[1]
    M = Ft @ Ft.T / T
    w, V = np.linalg.eigh(M)
    o = np.argsort(-w)
    V = V[:, o]
    G2 = Q @ V
    F2 = V.T @ Ft
    sgn = np.where(F2.mean(axis=1) < 0, -1.0, 1.0)
    G2 = G2 * sgn
    F2 = F2 * sgn[:, None]
    return G2, F2


def factors_given(G, ts):
    A = np.einsum("ik,tij,jl->tkl", G, ZtZ[ts], G, optimize=True)
    b = np.einsum("ik,ti->tk", G, Zty[ts], optimize=True)
    F = np.linalg.solve(A, b[:, :, None])[:, :, 0]
    return F.T  # KxT


def gamma_given(F, ts):
    T = len(ts)
    ff = np.einsum("kt,lt->tkl", F, F)  # T,K,K
    A = np.einsum("tkl,tij->kilj", ff, ZtZ[ts], optimize=True).reshape(K * 30, K * 30)
    b = np.einsum("kt,ti->ki", F, Zty[ts], optimize=True).reshape(K * 30)
    g = np.linalg.solve(A, b)
    return g.reshape(K, 30).T


def fit(ts, G0=None, tol=1e-10, maxit=5000):
    ts = np.asarray(ts)
    if G0 is None:
        X = Zty[ts].T
        U, S, Vt = np.linalg.svd(X, full_matrices=False)
        G = U[:, :K]
    else:
        G = G0
    F = factors_given(G, ts)
    G, F = normalize(G, F)
    for it in range(maxit):
        Gn = gamma_given(F, ts)
        Fn = factors_given(Gn, ts)
        Gn, Fn = normalize(Gn, Fn)
        diff = np.max(np.abs(Gn - G))
        G, F = Gn, Fn
        if diff < tol:
            break
    return G, F


T = len(dates)
# ---------- in-sample
all_ts = np.arange(T)
G_is, F_is = fit(all_ts)
fit_is = np.empty(len(df))
for j, ts in enumerate(all_ts):
    fit_is[idx[j]] = Zs[j] @ G_is @ F_is[:, j]
os.makedirs("/output", exist_ok=True)
pd.DataFrame({"cusip": df["cusip"], "date": df["date"], "actual": df["r_dts"],
              "fitted": fit_is}).to_parquet("/output/in_sample_fit.parquet", index=False)
rows = [(INST[i], k + 1, G_is[i, k]) for k in range(K) for i in range(30)]
pd.DataFrame(rows, columns=["instrument", "factor", "gamma"]).to_parquet(
    "/output/in_sample_gammas.parquet", index=False)

# ---------- out-of-sample
first = np.searchsorted(dates, np.datetime64("2006-08-01"))
oos_parts, fac_rows, tr_parts, gam_parts = [], [], [], []
G_prev = None
for t in range(first, T):
    if pd.Timestamp(dates[t]) > pd.Timestamp("2020-09-30"):
        break
    ts = np.arange(0, t)
    G, F = fit(ts, G_prev)
    G_prev = G
    fbar = F.mean(axis=1)
    Z = Zs[t]
    y = ys[t]
    D = Z @ G
    exp_ = D @ fbar
    fr, *_ = np.linalg.lstsq(D, y, rcond=None)
    fitted = D @ fr
    ii = idx[t]
    oos_parts.append(pd.DataFrame({
        "cusip": df["cusip"].to_numpy()[ii], "date": df["date"].to_numpy()[ii],
        "actual": y, "fitted": fitted, "expected": exp_,
        "r_exc": df["r_exc"].to_numpy()[ii], "scale_den": df["scale_den"].to_numpy()[ii]}))
    fac_rows.append([dates[t]] + list(fr))
    tf = pd.DataFrame(F.T, columns=[f"f{k+1}" for k in range(K)])
    tf.insert(0, "position", np.arange(len(ts)))
    tf.insert(0, "date", dates[t])
    tr_parts.append(tf)
    ym = pd.Timestamp(dates[t]).strftime("%Y-%m")
    gam_parts.append(pd.DataFrame({
        "refit_month": ym,
        "instrument": [INST[i] for k in range(K) for i in range(30)],
        "factor": [k + 1 for k in range(K) for i in range(30)],
        "gamma": [G[i, k] for k in range(K) for i in range(30)]}))

pd.concat(oos_parts, ignore_index=True).to_parquet("/output/oos_predictions.parquet", index=False)
pd.DataFrame(fac_rows, columns=["date"] + [f"f{k+1}" for k in range(K)]).to_parquet(
    "/output/factors_oos.parquet", index=False)
pd.concat(tr_parts, ignore_index=True).to_parquet("/output/train_factors.parquet", index=False)
pd.concat(gam_parts, ignore_index=True).to_parquet("/output/gammas.parquet", index=False)
