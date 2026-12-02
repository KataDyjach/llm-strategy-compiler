import os
import numpy as np
import pandas as pd

IN = "/inputs"
OUT = "/output"


def load_annual(fn):
    cols = ["GVKEY", "LINKPRIM", "datadate", "sale", "ebitda"]
    return pd.read_parquet(os.path.join(IN, fn), columns=cols)


def main():
    ann = pd.concat([load_annual("ccm_annual.parquet"),
                     load_annual("ccm_annual_d1.parquet")], ignore_index=True)
    ann["datadate"] = pd.to_datetime(ann["datadate"])
    ann["GVKEY"] = ann["GVKEY"].astype("int64")

    # resolve duplicate rows: prefer rows with both items present, then primary links
    prio = ann["LINKPRIM"].map({"P": 0, "C": 1, "J": 2, "N": 3}).fillna(4)
    complete = (ann["sale"].notna() & ann["ebitda"].notna()).astype(int)
    ann["_c"] = -complete
    ann["_p"] = prio
    ann = ann.sort_values(["GVKEY", "datadate", "_c", "_p"])
    ann = ann.drop_duplicates(["GVKEY", "datadate"], keep="first")

    # ratio; undefined if EBITDA is not positive (ratio not meaningful)
    e = ann["ebitda"]
    val = (ann["sale"] - e) / e
    val = val.where(e > 0)
    ann["val"] = val.astype("float64")
    ann["start"] = ann["datadate"].dt.year * 12 + ann["datadate"].dt.month - 1 + 6
    ann = ann[["GVKEY", "start", "val"]].sort_values("start")

    link = pd.read_parquet(os.path.join(IN, "link.parquet"), columns=["cusip", "date", "gvkey"])
    link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
    link["date"] = pd.to_datetime(link["date"])
    link["m"] = link["date"].dt.year * 12 + link["date"].dt.month - 1
    link = link.drop_duplicates(["cusip", "date"], keep="first").reset_index(drop=True)
    link["gv"] = link["gvkey"].astype("Int64")

    has = link["gv"].notna()
    left = link.loc[has, ["gv", "m"]].copy()
    left["gv"] = left["gv"].astype("int64")
    left["idx"] = left.index
    left = left.sort_values("m")
    mg = pd.merge_asof(left, ann.rename(columns={"GVKEY": "gv"}),
                       left_on="m", right_on="start", by="gv", direction="backward")
    ok = (mg["m"] - mg["start"]) <= 11
    mg["val"] = mg["val"].where(ok)
    res = pd.Series(np.nan, index=link.index)
    res.loc[mg["idx"].values] = mg["val"].values

    out_date = (link["date"] + pd.offsets.MonthEnd(0)).astype("datetime64[ns]")
    out = pd.DataFrame({"cusip": link["cusip"].astype(str),
                        "date": out_date,
                        "value": res.astype("float64").values})
    out = out.drop_duplicates(["cusip", "date"])
    os.makedirs(OUT, exist_ok=True)
    out.to_parquet(os.path.join(OUT, "result.parquet"), index=False)


main()
