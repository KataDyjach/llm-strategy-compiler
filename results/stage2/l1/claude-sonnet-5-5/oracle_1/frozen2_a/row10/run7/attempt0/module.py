import numpy as np
import pandas as pd

def main():
    link = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "permno"])
    link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
    link = link.dropna(subset=["permno"])
    link["permno"] = link["permno"].astype("int64")
    link["date"] = pd.to_datetime(link["date"]).values.astype("datetime64[M]")
    link = link.drop_duplicates(["cusip", "date"])

    d = pd.read_parquet("/inputs/crsp_daily.parquet", columns=["PERMNO", "DlyCalDt", "DlyRet"])
    d = d.dropna(subset=["DlyRet"])
    d = d[(d["DlyRet"] > -1.0)]
    d["day"] = (pd.to_datetime(d["DlyCalDt"]).values.astype("datetime64[D]")
                .astype("int64"))
    d["PERMNO"] = d["PERMNO"].astype("int64")
    d = d.drop_duplicates(["PERMNO", "day"])
    d["key"] = d["PERMNO"].values * 100000 + d["day"].values
    d = d.sort_values("key")
    keys = d["key"].values
    r = d["DlyRet"].values.astype("float64")
    c1 = np.concatenate([[0.0], np.cumsum(r)])
    c2 = np.concatenate([[0.0], np.cumsum(r * r)])

    # market trading calendar
    idx = pd.read_parquet("/inputs/crsp_index_daily.parquet", columns=["dlycaldt", "vwretd"])
    idx = idx.dropna(subset=["vwretd"])
    cal = np.unique(pd.to_datetime(idx["dlycaldt"]).values.astype("datetime64[D]").astype("int64"))
    # also include stock days in case calendar is incomplete
    cal = np.unique(np.concatenate([cal, np.unique(d["day"].values)]))

    months = link["date"].values  # datetime64[M]
    mend = (months + 1).astype("datetime64[D]").astype("int64") - 1  # calendar month end
    pos = np.searchsorted(cal, mend, side="left") - 1
    valid = pos >= 0
    wend = np.where(valid, cal[np.clip(pos, 0, None)], 0)
    wstart = wend - 180  # exclusive

    pm = link["permno"].values
    lo = np.searchsorted(keys, pm * 100000 + wstart, side="right")
    hi = np.searchsorted(keys, pm * 100000 + wend, side="right")
    n = (hi - lo).astype("float64")
    s1 = c1[hi] - c1[lo]
    s2 = c2[hi] - c2[lo]
    with np.errstate(divide="ignore", invalid="ignore"):
        var = (s2 - s1 * s1 / n) / (n - 1)
    var = np.where(var < 0, 0.0, var)
    vol = np.sqrt(var * 252.0)
    vol = np.where((n >= 2) & valid, vol, np.nan)

    out = pd.DataFrame({
        "cusip": link["cusip"].values,
        "date": (months + 1).astype("datetime64[D]") - np.timedelta64(1, "D"),
        "value": vol,
    })
    out["date"] = out["date"].astype("datetime64[ns]")
    out["value"] = out["value"].astype("float64")
    import os
    os.makedirs("/output", exist_ok=True)
    out.to_parquet("/output/result.parquet", index=False)

main()
