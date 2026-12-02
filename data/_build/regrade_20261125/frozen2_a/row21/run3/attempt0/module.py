import pandas as pd
import numpy as np

IN = "/inputs/"

def midx(s):
    d = pd.to_datetime(s)
    return (d.dt.year * 12 + d.dt.month - 1).astype("int64")

def main():
    cols = ["GVKEY", "LINKPRIM", "datadate", "fyear", "at", "cogs", "dp", "pstk", "pstkl",
            "pstkrv", "sale", "seq", "ceq", "xt", "sich", "sic"]
    a1 = pd.read_parquet(IN + "ccm_annual.parquet", columns=cols)
    a2 = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=cols)
    a = pd.concat([a1, a2], ignore_index=True)

    # bank dp fallback
    b = pd.concat([pd.read_parquet(IN + "ccm_bank.parquet", columns=["GVKEY", "datadate", "dp"]),
                   pd.read_parquet(IN + "ccm_bank_d1.parquet", columns=["GVKEY", "datadate", "dp"])],
                  ignore_index=True)
    b = b.dropna(subset=["dp"]).drop_duplicates(["GVKEY", "datadate"]).rename(columns={"dp": "dp_b"})
    a = a.merge(b, on=["GVKEY", "datadate"], how="left")
    a["dp"] = a["dp"].fillna(a["dp_b"])

    # financial flag
    sic = a["sich"].where(a["sich"].notna() & (a["sich"] > 0), a["sic"].astype(float))
    fin = (sic >= 6000) & (sic <= 6999)

    pref = a["pstkrv"].fillna(a["pstkl"]).fillna(a["pstk"]).fillna(0.0)
    eq = (a["seq"] - pref).where(a["seq"].notna(), a["ceq"] - pref)

    prof_nf = (a["sale"] - a["cogs"]) / a["at"].where(a["at"] > 0)
    prof_f = (a["sale"] - a["xt"] + a["dp"]) / eq.where(eq > 0)
    a["prof"] = np.where(fin, prof_f, prof_nf)
    a["prof"] = a["prof"].replace([np.inf, -np.inf], np.nan)

    # dedupe: per gvkey-datadate prefer rows with a value, then primary link
    rank = {"P": 0, "C": 1, "J": 2, "N": 3}
    a["pr"] = a["LINKPRIM"].map(rank).fillna(4)
    a["has"] = a["prof"].notna().astype(int)
    a = a.sort_values(["GVKEY", "datadate", "has", "pr"], ascending=[True, True, False, True])
    a = a.drop_duplicates(["GVKEY", "datadate"], keep="first")
    # per gvkey-fyear keep latest datadate
    a = a.sort_values(["GVKEY", "fyear", "datadate"]).drop_duplicates(["GVKEY", "fyear"], keep="last")

    cur = a[["GVKEY", "fyear", "datadate", "prof"]].copy()
    lag = cur[["GVKEY", "fyear", "prof"]].copy()
    lag["fyear"] = lag["fyear"] + 5
    lag = lag.rename(columns={"prof": "prof_l"})
    cur = cur.merge(lag, on=["GVKEY", "fyear"], how="left")
    cur["chg"] = cur["prof"] - cur["prof_l"]
    cur["m0"] = midx(cur["datadate"]) + 6

    parts = []
    for k in range(12):
        t = cur[["GVKEY", "datadate", "chg"]].copy()
        t["mi"] = cur["m0"] + k
        parts.append(t)
    ex = pd.concat(parts, ignore_index=True)
    ex = ex.sort_values(["GVKEY", "mi", "datadate"]).drop_duplicates(["GVKEY", "mi"], keep="last")
    ex = ex[["GVKEY", "mi", "chg"]]

    lk = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
    lk["cusip"] = lk["cusip"].astype(str).str.strip().str.upper()
    d = pd.to_datetime(lk["date"])
    lk["mi"] = (d.dt.year * 12 + d.dt.month - 1).astype("int64")
    lk["date"] = (d + pd.offsets.MonthEnd(0)).astype("datetime64[ns]")
    lk = lk.drop_duplicates(["cusip", "date"])
    lk["GVKEY"] = lk["gvkey"].astype("Int64")
    has = lk["GVKEY"].notna()
    k1 = lk[has].copy()
    k1["GVKEY"] = k1["GVKEY"].astype("int64")
    k1 = k1.merge(ex, on=["GVKEY", "mi"], how="left")
    lk["value"] = np.nan
    lk.loc[has, "value"] = k1["chg"].to_numpy()  # same order as lk[has]
    out = lk[["cusip", "date", "value"]].copy()
    out["value"] = out["value"].astype("float64")

    import os
    os.makedirs("/output", exist_ok=True)
    out.to_parquet("/output/result.parquet", index=False)

main()
