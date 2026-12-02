import numpy as np
import pandas as pd

def main():
    link = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "permno"])
    link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
    link["date"] = pd.to_datetime(link["date"]).astype("datetime64[ns]")
    link["permno"] = link["permno"].astype("Int64")
    link = link.drop_duplicates(["cusip", "date"], keep="first").reset_index(drop=True)

    daily = pd.read_parquet("/inputs/crsp_daily.parquet", columns=["PERMNO", "DlyCalDt", "DlyRet"])
    daily = daily.dropna(subset=["DlyRet"])
    daily["d"] = pd.to_datetime(daily["DlyCalDt"]).astype("datetime64[ns]")
    daily = daily.drop_duplicates(["PERMNO", "d"])
    daily = daily.sort_values("d").reset_index(drop=True)
    d_vals = daily["d"].values
    d_perm = daily["PERMNO"].values.astype("int64")
    d_ret = daily["DlyRet"].values.astype("float64")

    idx = pd.read_parquet("/inputs/crsp_index_daily.parquet", columns=["dlycaldt", "vwretd"])
    cal = pd.to_datetime(idx.loc[idx["vwretd"].notna(), "dlycaldt"]).astype("datetime64[ns]")
    cal = np.sort(cal.unique())

    link["month_end"] = link["date"] + pd.offsets.MonthEnd(0)
    link["value"] = np.nan

    months = np.sort(link["month_end"].unique())
    for me in months:
        pos = np.searchsorted(cal, me, side="left") - 1  # latest date strictly < me
        if pos < 0:
            continue
        end = cal[pos]
        start = end - np.timedelta64(180, "D")
        lo = np.searchsorted(d_vals, start, side="right")  # strictly after start
        hi = np.searchsorted(d_vals, end, side="right")    # through end
        if hi <= lo:
            continue
        sub = pd.DataFrame({"p": d_perm[lo:hi], "r": d_ret[lo:hi]})
        g = sub.groupby("p")["r"]
        st = g.std(ddof=1)
        cn = g.count()
        vol = (st * np.sqrt(252.0)).where(cn >= 2)
        m = (link["month_end"].values == me) & link["permno"].notna().values
        pm = link.loc[m, "permno"].astype("int64")
        link.loc[m, "value"] = pm.map(vol).values.astype("float64")

    out = pd.DataFrame({
        "cusip": link["cusip"].astype(str),
        "date": link["month_end"].astype("datetime64[ns]"),
        "value": link["value"].astype("float64"),
    })
    import os
    os.makedirs("/output", exist_ok=True)
    out.to_parquet("/output/result.parquet", index=False)

main()
