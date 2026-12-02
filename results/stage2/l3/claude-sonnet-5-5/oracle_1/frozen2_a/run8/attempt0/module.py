import os
import numpy as np
import pandas as pd

INP = "/inputs/prepared_panel.parquet"
OUT = "/output"
os.makedirs(OUT, exist_ok=True)

CHARS = ["age", "coupon", "fce_val", "bp", "dte", "mom6_eq", "ep", "mcap", "eq_vol",
         "firm_debt", "mom6_m", "mom6_ind", "mom6_rat", "bk_lev", "mkt_lev", "turn_vol",
         "op_lev", "prof", "prof_chg", "rating", "d2d", "bond_skew_m", "mom6_spread",
         "spread_to_d2d", "bond_vol_m", "var_m", "vix_beta", "oas", "spread_dur"]
INSTR = CHARS + ["const"]
K = 5
P = 30

df = pd.read_parquet(INP, columns=["cusip", "date"] + CHARS + ["r_dts", "r_exc", "scale_den"])
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df = df.dropna(subset=["r_dts"]).reset_index(drop=True)
df[CHARS] = df[CHARS].fillna(0.0)  # missing rank-standardised characteristic -> cross-sectional midpoint
df = df.sort_values(["date", "cusip"]).reset_index(drop=True)

dates = np.array(sorted(df["date"].unique()))
T = len(dates)
Zall = np.column_stack([df[CHARS].to_numpy(float), np.ones(len(df))])
yall = df["r_dts"].to_numpy(float)
date_idx = np.searchsorted(dates, df["date"].to_numpy())
bounds = np.searchsorted(date_idx, np.arange(T + 1))

ZtZ = np.zeros((T, P, P))
Zty = np.zeros((T, P))
for s in range(T):
    a, b = bounds[s], bounds[s + 1]
    Z = Zall[a:b]
    ZtZ[s] = Z.T @ Z
    Zty[s] = Z.T @ yall[a:b]


def factors_given(G, idx):
    # f_s = (G'Z'ZG)^-1 G'Z'y
    A = np.einsum("pk,spq,ql->skl", G, ZtZ[idx], G)
    b = Zty[idx] @ G
    return np.linalg.solve(A, b[:, :, None])[:, :, 0]


def normalise(G, F):
    Q, R = np.linalg.qr(G)
    F2 = F @ R.T  # f_new = R f
    M = F2.T @ F2 / len(F2)
    w, V = np.linalg.eigh(M)
    o = np.argsort(-w)
    V = V[:, o]
    G2 = Q @ V
    F3 = F2 @ V
    sgn = np.where(F3.mean(0) < 0, -1.0, 1.0)
    return G2 * sgn, F3 * sgn


def fit(idx, G0=None, tol=1e-10, maxit=5000):
    idx = np.asarray(idx)
    if G0 is None:
        S = Zty[idx].T @ Zty[idx]
        w, V = np.linalg.eigh(S)
        G0 = V[:, np.argsort(-w)[:K]]
    G = G0
    for it in range(maxit):
        F = factors_given(G, idx)
        A = np.einsum("spq,sk,sl->pkql", ZtZ[idx], F, F).reshape(P * K, P * K)
        b = np.einsum("sp,sk->pk", Zty[idx], F).reshape(-1)
        Gn = np.linalg.solve(A, b).reshape(P, K)
        Qn, _ = np.linalg.qr(Gn)
        Qo, _ = np.linalg.qr(G)
        diff = np.abs(Qn @ Qn.T - Qo @ Qo.T).max()
        G = Qn
        if diff < tol:
            break
    F = factors_given(G, idx)
    G, F = normalise(G, F)
    F = factors_given(G, idx)
    return G, F


first_train_end = np.datetime64("2006-07-31")
start_fc = int(np.searchsorted(dates, np.datetime64("2006-08-31")))
assert dates[0] == np.datetime64("2003-08-31")

oos_parts, fo_rows, tf_parts, gam_parts = [], [], [], []
G_prev = None
for t in range(start_fc, T):
    idx = np.arange(0, t)
    G, F = fit(idx, G_prev)
    G_prev = G
    fmean = F.mean(0)
    a, b = bounds[t], bounds[t + 1]
    Z = Zall[a:b]
    y = yall[a:b]
    D = Z @ G
    freal = np.linalg.lstsq(D, y, rcond=None)[0]
    sub = df.iloc[a:b]
    oos_parts.append(pd.DataFrame({
        "cusip": sub["cusip"].to_numpy(), "date": sub["date"].to_numpy(),
        "actual": y, "fitted": D @ freal, "expected": D @ fmean,
        "r_exc": sub["r_exc"].to_numpy(), "scale_den": sub["scale_den"].to_numpy()}))
    fo_rows.append([dates[t]] + list(freal))
    tf = pd.DataFrame(F, columns=[f"f{k+1}" for k in range(K)])
    tf.insert(0, "position", np.arange(len(F)))
    tf.insert(0, "date", dates[t])
    tf_parts.append(tf)
    ref = pd.Timestamp(dates[t]).strftime("%Y-%m")
    gam_parts.append(pd.DataFrame({
        "refit_month": ref,
        "instrument": np.repeat(INSTR, K),
        "factor": np.tile(np.arange(1, K + 1), P),
        "gamma": G.reshape(-1)}))

pd.concat(oos_parts, ignore_index=True).to_parquet(f"{OUT}/oos_predictions.parquet", index=False)
fo = pd.DataFrame(fo_rows, columns=["date"] + [f"f{k+1}" for k in range(K)])
fo["date"] = pd.to_datetime(fo["date"])
fo.to_parquet(f"{OUT}/factors_oos.parquet", index=False)
pd.concat(tf_parts, ignore_index=True).to_parquet(f"{OUT}/train_factors.parquet", index=False)
pd.concat(gam_parts, ignore_index=True).to_parquet(f"{OUT}/gammas.parquet", index=False)

# in-sample fit over all months
G, F = fit(np.arange(T), None)
fitted = np.empty(len(df))
for s in range(T):
    a, b = bounds[s], bounds[s + 1]
    fitted[a:b] = (Zall[a:b] @ G) @ F[s]
pd.DataFrame({"cusip": df["cusip"].to_numpy(), "date": df["date"].to_numpy(),
              "actual": yall, "fitted": fitted}).to_parquet(f"{OUT}/in_sample_fit.parquet", index=False)
pd.DataFrame({"instrument": np.repeat(INSTR, K),
              "factor": np.tile(np.arange(1, K + 1), P),
              "gamma": G.reshape(-1)}).to_parquet(f"{OUT}/in_sample_gammas.parquet", index=False)
