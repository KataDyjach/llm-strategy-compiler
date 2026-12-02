import numpy as np
import pandas as pd

IN = "/inputs/"

def load_q(fn):
    cols = ["GVKEY", "datadate", "fyearq", "fqtr", "rdq", "atq", "saleq"]
    d = pd.read_parquet(IN + fn, columns=cols)
    return d

def main():
    link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
    link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
    link["date"] = pd.to_datetime(link["date"]).astype("datetime64[ns]")
    link["mi"] = (link["date"].dt.year * 12 + link["date"].dt.month - 1).astype("int64")
    link["gvkey"] = link["gvkey"].astype("Int64")

    q = pd.concat([load_q("ccm_quarterly.parquet"), load_q("ccm_quarterly_d1.parquet")],
                  ignore_index=True)
    gv = link["gvkey"].dropna().astype("int64").unique()
    q = q[q["GVKEY"].isin(gv)].copy()
    q["dd"] = pd.to_datetime(q["datadate"])
    q["rd"] = pd.to_datetime(q["rdq"], errors="coerce")
    q["ok"] = (q["saleq"].notna() & (q["atq"] > 0)).astype(int)
    # dedupe (gvkey, datadate): prefer complete rows, then earliest report date
    q = q.sort_values(["GVKEY", "dd", "ok", "rd"], ascending=[True, True, False, True])
    q = q.drop_duplicates(["GVKEY", "dd"], keep="first")
    q["pos"] = (q["fyearq"] * 4 + q["fqtr"]).astype("int64")
    q = q.sort_values(["GVKEY", "pos", "dd"]).drop_duplicates(["GVKEY", "pos"], keep="last")
    q["ratio"] = np.where(q["ok"] == 1, q["saleq"] / q["atq"], np.nan)

    # usable date
    fallback = q["dd"] + pd.offsets.MonthEnd(0) + pd.offsets.MonthEnd(4)
    use_rd = q["rd"].notna() & (q["rd"] >= q["dd"])
    usable = q["rd"].where(use_rd, fallback)
    q["u"] = (usable.dt.year * 12 + usable.dt.month - 1).astype("int64")

    # rolling std over up to 80 fiscal-quarter positions, min 10 obs
    stds = []
    for g, d in q.groupby("GVKEY", sort=False):
        s = pd.Series(d["ratio"].values, index=d["pos"].values)
        full = s.reindex(np.arange(s.index.min(), s.index.max() + 1))
        r = full.rolling(80, min_periods=10).std()
        stds.append(pd.DataFrame({"GVKEY": g, "pos": d["pos"].values,
                                  "sd": r.loc[d["pos"].values].values}))
    sd = pd.concat(stds, ignore_index=True)
    q = q.merge(sd, on=["GVKEY", "pos"], how="left")

    # newest usable quarter per (gvkey, month)
    q = q.sort_values(["u", "GVKEY", "pos"]).reset_index(drop=True)
    q["cmax"] = q.groupby("GVKEY")["pos"].cummax()
    q = q[["GVKEY", "u", "pos", "cmax", "sd"]]
    info = q[["GVKEY", "pos", "u", "sd"]].rename(columns={"pos": "cmax", "u": "u_n", "sd": "sd_n"})
    q = q[["GVKEY", "u", "cmax"]].merge(info, on=["GVKEY", "cmax"], how="left")
    q = q.sort_values("u").reset_index(drop=True)

    L = link[link["gvkey"].notna()][["cusip", "mi", "gvkey"]].copy()
    L["GVKEY"] = L["gvkey"].astype("int64")
    L = L.sort_values("mi").reset_index(drop=True)
    m = pd.merge_asof(L, q[["GVKEY", "u", "u_n", "sd_n"]], left_on="mi", right_on="u",
                      by="GVKEY", direction="backward")
    valid = m["u_n"].notna() & (m["mi"] <= m["u_n"] + 5)
    m["value"] = np.where(valid, m["sd_n"], np.nan)
    m = m[["cusip", "mi", "value"]]

    out = link[["cusip", "mi"]].merge(m, on=["cusip", "mi"], how="left")
    out = out.drop_duplicates(["cusip", "mi"])
    yr = out["mi"] // 12
    mo = out["mi"] % 12 + 1
    out["date"] = (pd.to_datetime(dict(year=yr, month=mo, day=1)) + pd.offsets.MonthEnd(0)).astype("datetime64[ns]")
    out["value"] = out["value"].astype("float64")
    out = out[["cusip", "date", "value"]]
    import os
    os.makedirs("/output", exist_ok=True)
    out.to_parquet("/output/result.parquet", index=False)

main()
