import numpy as np
import pandas as pd

IN = "/inputs/"


def mper(s):
    d = pd.to_datetime(s)
    return (d.dt.year * 12 + d.dt.month - 1).astype("int64")


def load_fx():
    fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
    fx = fx[fx["tocurm"].isin(["USD", "CAD"])]
    fx["m"] = mper(fx["datadate"])
    p = fx.pivot_table(index="m", columns="tocurm", values="exratm", aggfunc="first")
    r = pd.Series(np.nan, index=p.index)
    if "USD" in p and "CAD" in p:
        r = p["USD"] / p["CAD"]  # USD per CAD
    return r


def collapse(df, keys, prio=None):
    if prio is not None:
        df = df.assign(_p=df[prio].map({"P": 0, "C": 1, "J": 2, "N": 3}).fillna(4)).sort_values("_p")
        df = df.drop(columns="_p")
    return df.groupby(keys, as_index=False, sort=False).first()


def expand(rec, start_col, horizon):
    """rec: gvkey, datadate(period int), start(period int), F. returns gvkey, m, dd, F, off"""
    n = len(rec)
    off = np.tile(np.arange(horizon), n)
    out = pd.DataFrame({
        "gvkey": np.repeat(rec["gvkey"].values, horizon),
        "dd": np.repeat(rec["dd"].values, horizon),
        "F": np.repeat(rec["F"].values, horizon),
        "off": off,
    })
    out["m"] = np.repeat(rec[start_col].values, horizon) + off
    out = out.sort_values(["gvkey", "m", "dd"]).drop_duplicates(["gvkey", "m"], keep="last")
    return out


def main():
    fxr = load_fx()

    # ---------- annual ----------
    cols = ["GVKEY", "LINKPRIM", "datadate", "dlc", "dltt"]
    a1 = pd.read_parquet(IN + "ccm_annual.parquet", columns=cols)
    a1["cur"] = "USD"
    a2 = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=cols + ["curncd"]).rename(columns={"curncd": "cur"})
    a2["cur"] = a2["cur"].fillna("CAD")
    a1 = collapse(a1, ["GVKEY", "datadate"], "LINKPRIM")
    a2 = collapse(a2, ["GVKEY", "datadate"], "LINKPRIM")
    a1["cur"] = "USD"
    a = pd.concat([a1, a2.drop(columns=["cur"]).assign(cur="CAD")], ignore_index=True)
    a = a.drop_duplicates(["GVKEY", "datadate"], keep="first")
    a["dd"] = mper(a["datadate"])
    anyd = a["dlc"].notna() | a["dltt"].notna()
    a["F"] = np.where(anyd, a["dlc"].fillna(0) + 0.5 * a["dltt"].fillna(0), np.nan)
    fxv = a["dd"].map(fxr)
    a["F"] = np.where(a["cur"] == "CAD", a["F"] * fxv, a["F"])
    a = a.rename(columns={"GVKEY": "gvkey"})
    a["start"] = a["dd"] + 6
    ae = expand(a[["gvkey", "dd", "start", "F"]], "start", 36)
    ae = ae[ae["off"] < 12]  # newest usable record chosen first, then window check
    ae = ae[["gvkey", "m", "F"]].rename(columns={"F": "F_a"})
    # window check: the newest usable record must itself be within window
    # (expand horizon 36 keeps newest; off>=12 are dropped above)

    # ---------- quarterly ----------
    q1 = pd.read_parquet(IN + "ccm_quarterly.parquet", columns=["GVKEY", "datadate", "rdq", "dlcq", "dlttq"])
    q2 = pd.read_parquet(IN + "ccm_quarterly_d1.parquet", columns=["GVKEY", "datadate", "rdq", "dlttq", "curncdq"])
    q1 = q1.groupby(["GVKEY", "datadate"], as_index=False, sort=False).first()
    q2 = q2.groupby(["GVKEY", "datadate"], as_index=False, sort=False).first()
    q1["cur"] = "USD"
    q2["cur"] = "CAD"
    q2["dlcq"] = np.nan
    q = pd.concat([q1, q2], ignore_index=True).drop_duplicates(["GVKEY", "datadate"], keep="first")
    dd = pd.to_datetime(q["datadate"])
    rd = pd.to_datetime(q["rdq"], errors="coerce")
    ddm = dd.dt.year * 12 + dd.dt.month - 1
    rdm = rd.dt.year * 12 + rd.dt.month - 1
    ok = rd.notna() & (rd >= dd)
    q["dd"] = ddm.astype("int64")
    q["start"] = np.where(ok, rdm, ddm + 4).astype("int64")
    has = q["dlttq"].notna() | q["dlcq"].notna()
    F = np.where(has, q["dlcq"].fillna(0) + 0.5 * q["dlttq"].fillna(0), np.nan)
    F = np.where(q["cur"] == "CAD", np.nan, F)  # no current-debt item for CAD quarterly
    q["F"] = F
    q = q.rename(columns={"GVKEY": "gvkey"})
    qe = expand(q[["gvkey", "dd", "start", "F"]], "start", 24)
    qe = qe[qe["off"] < 6][["gvkey", "m", "F"]].rename(columns={"F": "F_q"})

    # ---------- bond panel ----------
    lk = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
    lk["cusip"] = lk["cusip"].astype(str).str.strip().str.upper()
    lk["m"] = mper(lk["date"])
    lk = lk[["cusip", "m", "gvkey"]].drop_duplicates(["cusip", "m"])
    eq = pd.read_parquet(IN + "supplied_equity.parquet", columns=["cusip", "date", "mcap", "sd_E", "mu_E"])
    eq["cusip"] = eq["cusip"].astype(str).str.strip().str.upper()
    eq["date"] = pd.to_datetime(eq["date"]).astype("datetime64[ns]")
    eq["m"] = mper(eq["date"])
    eq = eq.drop_duplicates(["cusip", "m"])
    df = eq.merge(lk, on=["cusip", "m"], how="left")
    df["gvkey"] = df["gvkey"].astype("Int64")
    df["gk"] = df["gvkey"].astype("float64")
    ae["gk"] = ae["gvkey"].astype("float64")
    qe["gk"] = qe["gvkey"].astype("float64")
    df = df.merge(ae[["gk", "m", "F_a"]], on=["gk", "m"], how="left")
    df = df.merge(qe[["gk", "m", "F_q"]], on=["gk", "m"], how="left")
    F = df["F_q"].where(df["F_q"].notna(), df["F_a"]).values
    E = df["mcap"].values / 1000.0  # millions USD
    sE = df["sd_E"].values
    mu = df["mu_E"].values
    valid = (F > 0) & (E > 0) & (sE > 0) & np.isfinite(mu) & np.isfinite(F) & np.isfinite(E) & np.isfinite(sE)
    with np.errstate(all="ignore"):
        V = E + F
        sV = E / V * sE + F / V * (0.05 + 0.25 * sE)
        dtd = (np.log(V / F) + mu - 0.5 * sV ** 2) / sV
    dtd = np.where(valid & np.isfinite(dtd), dtd, np.nan)
    out = pd.DataFrame({"cusip": df["cusip"].astype(str), "date": df["date"], "value": dtd.astype("float64")})
    import os
    os.makedirs("/output", exist_ok=True)
    out.to_parquet("/output/result.parquet", index=False)


main()
