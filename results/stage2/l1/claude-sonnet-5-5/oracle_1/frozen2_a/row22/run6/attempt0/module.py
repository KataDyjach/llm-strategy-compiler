import re
import numpy as np
import pandas as pd

SP = ["AAA", "AA+", "AA", "AA-", "A+", "A", "A-", "BBB+", "BBB", "BBB-",
      "BB+", "BB", "BB-", "B+", "B", "B-", "CCC+", "CCC", "CCC-", "CC", "C", "D"]
MAP = {k: i + 1 for i, k in enumerate(SP)}
MOODY = ["AAA", "AA1", "AA2", "AA3", "A1", "A2", "A3", "BAA1", "BAA2", "BAA3",
         "BA1", "BA2", "BA3", "B1", "B2", "B3", "CAA1", "CAA2", "CAA3", "CA", "C"]
for i, k in enumerate(MOODY):
    MAP[k] = i + 1
for k in ["DDD", "DD", "RD", "SD", "D"]:
    MAP[k] = 22
NR = {"NR", "NA", "WR", "WD", "NR*", "N/R", "NOT RATED", "WITHDRAWN", ""}


def conv(r):
    if r is None:
        return None
    s = str(r).upper().replace(" ", "")
    if s in NR:
        return np.nan
    if s in MAP:
        return float(MAP[s])
    s2 = re.sub(r"[^A-Z0-9+\-]", "", s)
    if s2 in MAP:
        return float(MAP[s2])
    if s2 in NR:
        return np.nan
    return None  # unknown -> drop


def main():
    panel = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date"])
    panel["cusip"] = panel["cusip"].astype(str).str.strip().str.upper()
    panel["date"] = pd.to_datetime(panel["date"]).astype("datetime64[ns]")
    panel = panel.drop_duplicates(["cusip", "date"]).reset_index(drop=True)

    iss = pd.read_parquet("/inputs/fisd_issue.parquet", columns=["complete_cusip", "issue_id"])
    iss["cusip"] = iss["complete_cusip"].astype(str).str.strip().str.upper()
    iss = iss[["cusip", "issue_id"]].dropna().drop_duplicates()
    iss["issue_id"] = iss["issue_id"].astype("float64")

    rt = pd.read_parquet("/inputs/fisd_ratings.parquet")
    rt = rt[["issue_id", "rating", "rating_date", "rating_type"]].copy()
    rt["issue_id"] = rt["issue_id"].astype("float64")
    rt["rd"] = pd.to_datetime(rt["rating_date"], errors="coerce")
    rt = rt.dropna(subset=["rd", "issue_id"])
    uniq = rt["rating"].dropna().unique()
    cm = {u: conv(u) for u in uniq}
    rt["num"] = rt["rating"].map(cm)
    valid = rt["rating"].notna() & rt["rating"].map(lambda x: cm.get(x, None) is not None)
    rt = rt[valid]
    rt["me"] = (rt["rd"] + pd.offsets.MonthEnd(0)).dt.normalize().astype("datetime64[ns]")
    rt["rtype"] = rt["rating_type"].astype(str).str.strip().str.upper()
    rt = rt.sort_values(["issue_id", "rtype", "rd"])
    rt = rt.groupby(["issue_id", "rtype", "me"], as_index=False).tail(1)

    base = panel.merge(iss, on="cusip", how="left")
    base = base.dropna(subset=["issue_id"])
    base = base.sort_values("date").reset_index(drop=True)
    base["row"] = np.arange(len(base))

    cols = []
    for t, g in rt.groupby("rtype"):
        ev = g[["issue_id", "me", "num"]].sort_values("me")
        m = pd.merge_asof(base[["row", "date", "issue_id"]], ev,
                          left_on="date", right_on="me", by="issue_id",
                          direction="backward")
        m = m.sort_values("row")
        cols.append(m["num"].to_numpy())
    if cols:
        arr = np.vstack(cols)
        with np.errstate(all="ignore"):
            cnt = (~np.isnan(arr)).sum(axis=0)
            tot = np.nansum(arr, axis=0)
        val = np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)
    else:
        val = np.full(len(base), np.nan)
    base["value"] = val
    res = base.groupby(["cusip", "date"], as_index=False)["value"].mean()
    out = panel[["cusip", "date"]].merge(res, on=["cusip", "date"], how="left")
    out["value"] = out["value"].astype("float64")
    out["date"] = out["date"].astype("datetime64[ns]")
    import os
    os.makedirs("/output", exist_ok=True)
    out.to_parquet("/output/result.parquet", index=False)


main()
