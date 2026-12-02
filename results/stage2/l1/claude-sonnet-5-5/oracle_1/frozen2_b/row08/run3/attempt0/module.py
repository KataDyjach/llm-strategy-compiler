import numpy as np
import pandas as pd
import os

IN = "/inputs/"


def mi(s):
    return (s.dt.year * 12 + s.dt.month).astype("int64")


def load_family(path, is_d1):
    cols = ["GVKEY", "datadate", "fyearq", "fqtr", "rdq", "cogsq", "niq"]
    if is_d1:
        cols.append("curncdq")
    df = pd.read_parquet(IN + path, columns=cols)
    df["order"] = np.arange(len(df))
    df = df.dropna(subset=["datadate", "fyearq", "fqtr"])
    df["pri"] = df["cogsq"].isna().astype(int)
    df = df.sort_values(["pri", "order"], kind="stable")
    if not is_d1:
        df["curncdq"] = "USD"
    g = df.groupby(["GVKEY", "datadate"], sort=False)
    first = g[["rdq", "niq", "curncdq"]].first()
    top = df.drop_duplicates(["GVKEY", "datadate"]).set_index(["GVKEY", "datadate"])[["fyearq", "fqtr"]]
    out = top.join(first).reset_index()
    return out


def build_records():
    m = load_family("ccm_quarterly.parquet", False)
    d = load_family("ccm_quarterly_d1.parquet", True)
    d["curncdq"] = d["curncdq"].fillna("CAD")
    m = m[~m["GVKEY"].isin(set(d["GVKEY"]))]
    rec = pd.concat([m, d], ignore_index=True)
    rec = rec.rename(columns={"GVKEY": "gvkey", "curncdq": "cur"})
    rec["dd"] = pd.to_datetime(rec["datadate"], errors="coerce")
    rec["rd"] = pd.to_datetime(rec["rdq"], errors="coerce")
    rec = rec.dropna(subset=["dd"]).copy()
    rec["gvkey"] = rec["gvkey"].astype("int64")
    rec["idx"] = (4 * rec["fyearq"] + rec["fqtr"]).astype("int64")
    ddm = mi(rec["dd"])
    rec["ddm"] = ddm
    valid = rec["rd"].notna() & (rec["rd"] >= rec["dd"])
    rdm = (rec["rd"].dt.year.fillna(0) * 12 + rec["rd"].dt.month.fillna(0)).astype("int64")
    rec["um"] = np.where(valid, rdm, ddm + 4).astype("int64")
    rec = rec.sort_values(["gvkey", "idx", "dd"], kind="stable").reset_index(drop=True)
    rec["r"] = rec.groupby("gvkey").cumcount()
    # positions
    pos = rec["idx"].to_numpy().copy()
    dup = rec.duplicated(["gvkey", "idx"], keep=False)
    dg = set(rec.loc[dup, "gvkey"].unique())
    if dg:
        sub = rec.index[rec["gvkey"].isin(dg)]
        gv = rec["gvkey"].to_numpy()
        idxa = rec["idx"].to_numpy()
        prev_g = None
        prev_p = None
        for i in sub:
            g = gv[i]
            if g != prev_g:
                pos[i] = idxa[i]
            else:
                pos[i] = max(idxa[i], prev_p + 1)
            prev_g = g
            prev_p = pos[i]
    rec["pos"] = pos
    return rec


def window_sums(rec):
    base = rec[["gvkey", "pos", "niq", "um"]]
    S = rec["niq"].to_numpy().copy()
    wu = rec["um"].to_numpy().astype(float).copy()
    cur = rec[["gvkey", "pos"]].copy()
    for k in (1, 2, 3):
        b = base.copy()
        b["pos"] = b["pos"] + k
        b = b.rename(columns={"niq": "n_k", "um": "u_k"})
        mm = cur.merge(b, on=["gvkey", "pos"], how="left")
        S = S + mm["n_k"].to_numpy()
        wu = np.maximum(wu, mm["u_k"].to_numpy())
    rec["S"] = S
    rec["wu"] = wu
    return rec


def fx_table():
    fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
    fx = fx.dropna(subset=["exratm"])
    fx["m"] = mi(pd.to_datetime(fx["datadate"]))
    fx = fx.drop_duplicates(["m", "tocurm"], keep="first")
    usd = fx[fx["tocurm"] == "USD"].set_index("m")["exratm"]
    oth = fx.rename(columns={"tocurm": "cur", "exratm": "ex"})[["m", "cur", "ex"]]
    oth["usd"] = oth["m"].map(usd)
    oth["fx"] = oth["usd"] / oth["ex"]
    return oth[["m", "cur", "fx"]].rename(columns={"m": "ddm"})


def main():
    rec = window_sums(build_records())

    eq = pd.read_parquet(IN + "supplied_equity.parquet", columns=["cusip", "date", "mcap"])
    eq = eq.drop_duplicates(["cusip", "date"]).reset_index(drop=True)
    eq["ck"] = eq["cusip"].astype(str).str.strip().str.upper()
    eq["Mi"] = mi(pd.to_datetime(eq["date"]))

    lk = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
    lk["ck"] = lk["cusip"].astype(str).str.strip().str.upper()
    lk["Mi"] = mi(pd.to_datetime(lk["date"]))
    lk = lk.drop_duplicates(["ck", "Mi"])[["ck", "Mi", "gvkey"]]
    p = eq.merge(lk, on=["ck", "Mi"], how="left")
    p["value"] = np.nan
    ok = p["gvkey"].notna()
    q = p.loc[ok, ["gvkey", "Mi", "mcap"]].copy()
    q["gvkey"] = q["gvkey"].astype("int64")
    q["rowi"] = q.index
    q = q.sort_values("Mi", kind="stable")

    right = rec[["gvkey", "um", "r"]].sort_values(["gvkey", "um", "r"], kind="stable").copy()
    right["cm"] = right.groupby("gvkey")["r"].cummax()
    right = right.sort_values("um", kind="stable")[["gvkey", "um", "cm"]]
    right = right.rename(columns={"um": "um_a"})
    right["um_a"] = right["um_a"].astype("int64")
    q = pd.merge_asof(q, right, left_on="Mi", right_on="um_a", by="gvkey", direction="backward")
    q = q.dropna(subset=["cm"])
    q["cm"] = q["cm"].astype("int64")
    info = rec[["gvkey", "r", "um", "S", "wu", "ddm", "cur"]].rename(columns={"r": "cm"})
    q = q.merge(info, on=["gvkey", "cm"], how="left")
    fx = fx_table()
    q = q.merge(fx, on=["ddm", "cur"], how="left")
    q["fx"] = np.where(q["cur"] == "USD", 1.0, q["fx"])
    good = (q["Mi"] - q["um"] <= 5) & (q["Mi"] >= q["um"]) & (q["wu"] <= q["Mi"])
    mc = q["mcap"] / 1000.0
    val = q["S"] * q["fx"] / mc
    val = val.where(good & q["mcap"].notna() & (q["mcap"] != 0))
    val = val.replace([np.inf, -np.inf], np.nan)
    p.loc[q["rowi"].to_numpy(), "value"] = val.to_numpy()

    out = pd.DataFrame({"cusip": p["cusip"].astype(str), "date": pd.to_datetime(p["date"]),
                        "value": p["value"].astype("float64")})
    os.makedirs("/output", exist_ok=True)
    out.to_parquet("/output/result.parquet", index=False)


main()
