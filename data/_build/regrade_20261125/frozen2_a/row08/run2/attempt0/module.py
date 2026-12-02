import pandas as pd
import numpy as np

IN = "/inputs/"


def mnum(s):
    return s.dt.year * 12 + s.dt.month - 1


def load_q(fn, cur):
    cols = ["GVKEY", "datadate", "fyearq", "fqtr", "rdq", "niq"] + (["curncdq"] if cur else [])
    d = pd.read_parquet(IN + fn, columns=cols)
    d = d.groupby(["GVKEY", "datadate"], as_index=False, sort=False).first()
    if not cur:
        d["cur"] = "USD"
    else:
        d["cur"] = d["curncdq"].fillna("CAD")
        d = d.drop(columns=["curncdq"])
    return d


def main():
    q = pd.concat([load_q("ccm_quarterly.parquet", False),
                   load_q("ccm_quarterly_d1.parquet", True)], ignore_index=True)
    q["dd"] = pd.to_datetime(q["datadate"], errors="coerce")
    q["rd"] = pd.to_datetime(q["rdq"], errors="coerce")
    q = q.dropna(subset=["dd", "fyearq", "fqtr"])

    # FX
    fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
    fx["m"] = mnum(pd.to_datetime(fx["datadate"]))
    fx = fx[fx["tocurm"].isin(["USD", "CAD"])]
    fx = fx.groupby(["m", "tocurm"])["exratm"].last().unstack()
    fx["usdcad"] = fx["USD"] / fx["CAD"]
    q["mdd"] = mnum(q["dd"])
    q["rate"] = np.where(q["cur"] == "USD", 1.0, q["mdd"].map(fx["usdcad"]))
    q["ni"] = q["niq"] * q["rate"]

    q["qidx"] = q["fyearq"].astype("int64") * 4 + q["fqtr"].astype("int64")
    q = q.sort_values(["GVKEY", "qidx", "dd"]).drop_duplicates(["GVKEY", "qidx"], keep="last")

    g = q.groupby("GVKEY")
    ni4 = q["ni"].copy()
    for k in (1, 2, 3):
        ok = (g["qidx"].shift(k) == q["qidx"] - k)
        v = g["ni"].shift(k).where(ok)
        ni4 = ni4 + v
    q["ni4"] = ni4

    valid = q["rd"].notna() & (q["rd"] >= q["dd"])
    q["m0"] = np.where(valid, mnum(q["rd"].fillna(q["dd"])), q["mdd"] + 4)
    q["ddn"] = q["dd"].values.astype("datetime64[ns]").astype("int64")
    q = q[["GVKEY", "m0", "ddn", "ni4"]].reset_index(drop=True)

    # cummax of datadate by m0 within gvkey
    cm = q.groupby(["GVKEY", "m0"], as_index=False)["ddn"].max()
    cm = cm.sort_values(["GVKEY", "m0"])
    cm["cmax"] = cm.groupby("GVKEY")["ddn"].cummax()
    cm = cm[["GVKEY", "m0", "cmax"]].rename(columns={"m0": "M"}).sort_values("M")

    ex = q.loc[q.index.repeat(6)].reset_index(drop=True)
    ex["M"] = ex["m0"] + np.tile(np.arange(6), len(q))
    ex = ex.sort_values("M")
    ex = pd.merge_asof(ex, cm, on="M", by="GVKEY", direction="backward")
    ex = ex[ex["ddn"] == ex["cmax"]]
    ex = ex.drop_duplicates(["GVKEY", "M"])[["GVKEY", "M", "ni4"]]
    ex = ex.rename(columns={"GVKEY": "gvkey"})
    ex["gvkey"] = ex["gvkey"].astype("int64")

    # link and equity
    lk = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
    lk["cusip"] = lk["cusip"].astype(str).str.strip().str.upper()
    lk["M"] = mnum(pd.to_datetime(lk["date"]))
    eq = pd.read_parquet(IN + "supplied_equity.parquet", columns=["cusip", "date", "mcap"])
    eq["cusip"] = eq["cusip"].astype(str).str.strip().str.upper()
    eq["M"] = mnum(pd.to_datetime(eq["date"]))
    eq = eq.drop_duplicates(["cusip", "M"])[["cusip", "M", "mcap"]]
    lk = lk.drop_duplicates(["cusip", "M"])

    lk["gvkey"] = lk["gvkey"].astype("Int64")
    lk["gk"] = lk["gvkey"].astype("float64")
    ex["gk"] = ex["gvkey"].astype("float64")
    df = lk.merge(ex[["gk", "M", "ni4"]], on=["gk", "M"], how="left")
    df = df.merge(eq, on=["cusip", "M"], how="left")
    mc = df["mcap"].where(df["mcap"] > 0)
    df["value"] = (df["ni4"] * 1000.0 / mc).astype("float64")
    df["value"] = df["value"].replace([np.inf, -np.inf], np.nan)
    y = df["M"] // 12
    mo = df["M"] % 12 + 1
    df["date"] = (pd.to_datetime(pd.DataFrame({"year": y, "month": mo, "day": 1}))
                  + pd.offsets.MonthEnd(0)).astype("datetime64[ns]")
    out = df[["cusip", "date", "value"]]
    import os
    os.makedirs("/output", exist_ok=True)
    out.to_parquet("/output/result.parquet", index=False)


main()
