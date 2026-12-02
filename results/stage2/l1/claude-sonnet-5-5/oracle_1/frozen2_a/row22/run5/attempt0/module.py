import pandas as pd, numpy as np, os

sp = {}
sp_list = ["AAA","AA+","AA","AA-","A+","A","A-","BBB+","BBB","BBB-","BB+","BB","BB-",
           "B+","B","B-","CCC+","CCC","CCC-","CC","C"]
for i, r in enumerate(sp_list):
    sp[r] = i + 1
for r in ["D", "SD", "DD", "DDD", "RD", "DDD+"]:
    sp[r] = 22
sp["CCC+"] = 17
mo = {}
mo_list = ["Aaa","Aa1","Aa2","Aa3","A1","A2","A3","Baa1","Baa2","Baa3","Ba1","Ba2","Ba3",
           "B1","B2","B3","Caa1","Caa2","Caa3","Ca","C"]
for i, r in enumerate(mo_list):
    mo[r] = i + 1


def conv(rating, rtype):
    if rating is None:
        return np.nan
    s = str(rating).strip()
    if rtype == "MR":
        if s in mo:
            return mo[s]
        return sp.get(s.upper(), np.nan) if s.upper() in ("D", "SD") else np.nan
    u = s.upper()
    if u in sp:
        return sp[u]
    if s in mo:
        return mo[s]
    return np.nan


def main():
    panel = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date"])
    panel["cusip"] = panel["cusip"].astype(str).str.strip().str.upper()
    panel["date"] = pd.to_datetime(panel["date"]).astype("datetime64[ns]")
    panel = panel.drop_duplicates(["cusip", "date"]).reset_index(drop=True)

    iss = pd.read_parquet("/inputs/fisd_issue.parquet", columns=["complete_cusip", "issue_id"])
    iss["cusip"] = iss["complete_cusip"].astype(str).str.strip().str.upper()
    iss["issue_id"] = iss["issue_id"].astype("float64")
    iss = iss[["cusip", "issue_id"]].dropna().drop_duplicates()

    rt = pd.read_parquet("/inputs/fisd_ratings.parquet")
    rt["issue_id"] = rt["issue_id"].astype("float64")
    rt["rating_date"] = pd.to_datetime(rt["rating_date"], errors="coerce").astype("datetime64[ns]")
    rt = rt.dropna(subset=["issue_id", "rating_date", "rating"])
    rt["rating_type"] = rt["rating_type"].astype(str).str.strip().str.upper()

    # resolve duplicate cusips: keep issue with most rating rows
    cnt = rt.groupby("issue_id").size().rename("n")
    iss = iss.merge(cnt, left_on="issue_id", right_index=True, how="left")
    iss["n"] = iss["n"].fillna(0)
    iss = iss.sort_values(["cusip", "n"], ascending=[True, False]).drop_duplicates("cusip")
    iss = iss[["cusip", "issue_id"]]

    panel = panel.merge(iss, on="cusip", how="left")

    # numeric ratings with NR as NaN (marks end of coverage)
    uniq = rt[["rating", "rating_type"]].drop_duplicates()
    uniq["num"] = [conv(a, b) for a, b in zip(uniq["rating"], uniq["rating_type"])]
    rt = rt.merge(uniq, on=["rating", "rating_type"], how="left")

    left = panel.dropna(subset=["issue_id"])[["issue_id", "date"]].drop_duplicates()
    left = left.sort_values("date").reset_index(drop=True)

    cols = []
    for t, g in rt.groupby("rating_type"):
        g = g[["issue_id", "rating_date", "num"]].sort_values("rating_date")
        m = pd.merge_asof(left, g, left_on="date", right_on="rating_date",
                          by="issue_id", direction="backward")
        left[f"r_{t}"] = m["num"].values
        cols.append(f"r_{t}")

    if cols:
        left["value"] = left[cols].mean(axis=1, skipna=True)
    else:
        left["value"] = np.nan
    left = left[["issue_id", "date", "value"]]

    out = panel.merge(left, on=["issue_id", "date"], how="left")
    out = out[["cusip", "date", "value"]].copy()
    out["value"] = out["value"].astype("float64")
    out["date"] = out["date"].astype("datetime64[ns]")
    os.makedirs("/output", exist_ok=True)
    out.to_parquet("/output/result.parquet", index=False)


main()
