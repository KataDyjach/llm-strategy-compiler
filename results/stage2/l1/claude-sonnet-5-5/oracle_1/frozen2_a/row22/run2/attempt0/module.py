import numpy as np
import pandas as pd
import os

# Numeric scale: 1 = AAA ... 22 = default
SP = ["AAA", "AA+", "AA", "AA-", "A+", "A", "A-", "BBB+", "BBB", "BBB-",
      "BB+", "BB", "BB-", "B+", "B", "B-", "CCC+", "CCC", "CCC-", "CC", "C", "D"]
MAP = {k: i + 1 for i, k in enumerate(SP)}
MOODY = ["AAA", "AA1", "AA2", "AA3", "A1", "A2", "A3", "BAA1", "BAA2", "BAA3",
         "BA1", "BA2", "BA3", "B1", "B2", "B3", "CAA1", "CAA2", "CAA3", "CA", "C"]
for i, k in enumerate(MOODY):
    MAP[k] = i + 1
for k in ["D", "DD", "DDD", "SD", "DEFAULT"]:
    MAP[k] = 22
MAP["AA1"] = 2; MAP["AA2"] = 3; MAP["AA3"] = 4


def main():
    panel = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date"])
    panel["cusip"] = panel["cusip"].astype(object).astype(str).str.strip().str.upper()
    panel["date"] = pd.to_datetime(panel["date"]).astype("datetime64[ns]")
    panel = panel.drop_duplicates(["cusip", "date"]).reset_index(drop=True)
    cus = set(panel["cusip"].unique())

    iss = pd.read_parquet("/inputs/fisd_issue.parquet", columns=["complete_cusip", "issue_id"])
    iss = iss.dropna(subset=["complete_cusip", "issue_id"])
    iss["cusip"] = iss["complete_cusip"].astype(str).str.strip().str.upper()
    iss = iss[iss["cusip"].isin(cus)][["cusip", "issue_id"]].drop_duplicates()

    rt = pd.read_parquet("/inputs/fisd_ratings.parquet")
    rt = rt.dropna(subset=["issue_id", "rating", "rating_date"])
    rt = rt[rt["issue_id"].isin(iss["issue_id"].unique())]
    r = rt["rating"].astype(str).str.strip().str.upper().str.replace(r"\s+", "", regex=True)
    rt = rt.assign(num=r.map(MAP).astype(float))
    # NR / unrecognised: treat NR as withdrawn (NaN); drop other unrecognised codes
    isnr = r.isin(["NR", "NR*", "WR", "NA", "WD", "NOTRATED"])
    rt = rt[rt["num"].notna() | isnr.reindex(rt.index)]
    rt["rdate"] = pd.to_datetime(rt["rating_date"], errors="coerce").astype("datetime64[ns]")
    rt = rt.dropna(subset=["rdate"])
    t = rt["rating_type"].astype(str).str.strip().str.upper()
    rt["agency"] = np.where(t.isin(["SPR", "SNP"]), "SP", t)
    rt = rt.merge(iss, on="issue_id", how="inner")
    ev = (rt.groupby(["agency", "cusip", "rdate"], sort=False)["num"]
            .mean().reset_index())  # mean of ties; NaN if all NR

    panel = panel.sort_values("date").reset_index(drop=True)
    cols = []
    for ag, g in ev.groupby("agency"):
        g = g[["cusip", "rdate", "num"]].sort_values("rdate")
        m = pd.merge_asof(panel[["cusip", "date"]], g, left_on="date", right_on="rdate",
                          by="cusip", direction="backward")
        cols.append(m["num"].to_numpy(dtype=float))
    if cols:
        arr = np.vstack(cols)
        cnt = (~np.isnan(arr)).sum(axis=0)
        s = np.nansum(arr, axis=0)
        val = np.where(cnt > 0, s / np.maximum(cnt, 1), np.nan)
    else:
        val = np.full(len(panel), np.nan)

    out = pd.DataFrame({"cusip": panel["cusip"].astype(str), "date": panel["date"],
                        "value": val.astype("float64")})
    os.makedirs("/output", exist_ok=True)
    out.to_parquet("/output/result.parquet", index=False)


main()
