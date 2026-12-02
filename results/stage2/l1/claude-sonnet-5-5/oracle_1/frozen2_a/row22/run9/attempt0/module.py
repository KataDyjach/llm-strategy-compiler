import numpy as np
import pandas as pd

SP = ["AAA", "AA+", "AA", "AA-", "A+", "A", "A-", "BBB+", "BBB", "BBB-",
      "BB+", "BB", "BB-", "B+", "B", "B-", "CCC+", "CCC", "CCC-", "CC", "C", "D"]
MAP = {k: i + 1 for i, k in enumerate(SP)}
MOODY = ["AAA", "AA1", "AA2", "AA3", "A1", "A2", "A3", "BAA1", "BAA2", "BAA3",
         "BA1", "BA2", "BA3", "B1", "B2", "B3", "CAA1", "CAA2", "CAA3", "CA", "C"]
for i, k in enumerate(MOODY):
    MAP[k] = i + 1
for k in ["SD", "DD", "DDD", "DEFAULT"]:
    MAP[k] = 22


def main():
    panel = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date"])
    panel["cusip"] = panel["cusip"].astype(object).astype(str).str.strip().str.upper()
    panel["date"] = pd.to_datetime(panel["date"]).astype("datetime64[ns]")
    panel = panel.drop_duplicates(["cusip", "date"]).reset_index(drop=True)

    iss = pd.read_parquet("/inputs/fisd_issue.parquet", columns=["complete_cusip", "issue_id"])
    iss["cusip"] = iss["complete_cusip"].astype(str).str.strip().str.upper()
    iss = iss[["cusip", "issue_id"]].dropna().drop_duplicates()
    iss["issue_id"] = iss["issue_id"].astype("float64")

    rt = pd.read_parquet("/inputs/fisd_ratings.parquet")
    rt["issue_id"] = rt["issue_id"].astype("float64")
    rt["rating_date"] = pd.to_datetime(rt["rating_date"], errors="coerce").astype("datetime64[ns]")
    rt = rt.dropna(subset=["issue_id", "rating_date"])
    r = rt["rating"].astype(str).str.upper().str.replace(r"\s+", "", regex=True)
    r = r.str.replace(r"[\*\(\)]", "", regex=True)
    rt["score"] = r.map(MAP).astype("float64")  # NR / unknown -> NaN (overrides prior)
    rt["agency"] = rt["rating_type"].astype(str).str.strip().str.upper().replace({"SNP": "SPR"})
    rt = rt[["issue_id", "rating_date", "agency", "score"]]

    # restrict to issues in panel
    pm = panel.merge(iss, on="cusip", how="left")
    pm = pm[pm["issue_id"].notna()].copy()
    pm = pm.sort_values("date").reset_index(drop=True)
    rt = rt[rt["issue_id"].isin(pm["issue_id"].unique())]

    cols = []
    for ag, g in rt.groupby("agency"):
        g = g.sort_values(["rating_date"], kind="stable")
        # one event per issue/date: keep last
        g = g.drop_duplicates(["issue_id", "rating_date"], keep="last")
        m = pd.merge_asof(pm[["issue_id", "date"]].reset_index(), g[["issue_id", "rating_date", "score"]],
                          left_on="date", right_on="rating_date", by="issue_id",
                          direction="backward")
        m = m.sort_values("index")
        pm["s_" + ag] = m["score"].values
        cols.append("s_" + ag)

    if cols:
        pm["value"] = pm[cols].mean(axis=1, skipna=True)
    else:
        pm["value"] = np.nan
    out = pm.groupby(["cusip", "date"], as_index=False)["value"].mean()
    out = panel[["cusip", "date"]].merge(out, on=["cusip", "date"], how="left")
    out["value"] = out["value"].astype("float64")
    out["date"] = out["date"].astype("datetime64[ns]")
    import os
    os.makedirs("/output", exist_ok=True)
    out.to_parquet("/output/result.parquet", index=False)


main()
