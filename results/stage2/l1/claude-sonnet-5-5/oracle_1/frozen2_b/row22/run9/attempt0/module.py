import numpy as np
import pandas as pd

SP = ["AAA","AA+","AA","AA-","A+","A","A-","BBB+","BBB","BBB-","BB+","BB","BB-",
      "B+","B","B-","CCC+","CCC","CCC-","CC","C","D"]
MD = ["Aaa","Aa1","Aa2","Aa3","A1","A2","A3","Baa1","Baa2","Baa3","Ba1","Ba2","Ba3",
      "B1","B2","B3","Caa1","Caa2","Caa3","Ca","C","D"]
SPMAP = {k: float(i + 1) for i, k in enumerate(SP)}
MDMAP = {k: float(i + 1) for i, k in enumerate(MD)}

# panel
panel = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date"])
panel["cusip"] = panel["cusip"].astype(object).astype(str)
panel["date"] = pd.to_datetime(panel["date"]).astype("datetime64[ns]")
panel["key"] = panel["cusip"].str.strip().str.upper()
panel = panel.drop_duplicates(["cusip", "date"]).reset_index(drop=True)

# issue link: first record in file order per complete_cusip
iss = pd.read_parquet("/inputs/fisd_issue.parquet", columns=["complete_cusip", "issue_id"])
iss["key"] = iss["complete_cusip"].astype(str).str.strip().str.upper()
iss = iss.drop_duplicates("key", keep="first")[["key", "issue_id"]]
panel = panel.merge(iss, on="key", how="left")

# ratings
rt = pd.read_parquet("/inputs/fisd_ratings.parquet")
rt["row"] = np.arange(len(rt))
rt = rt[rt["issue_id"].isin(panel["issue_id"].dropna().unique())].copy()
rt["rating_type"] = rt["rating_type"].astype(str).str.strip()
rt = rt[rt["rating_type"].isin(["SPR", "MR"])]
rt["rdate"] = pd.to_datetime(rt["rating_date"], errors="coerce").astype("datetime64[ns]")
rt = rt[rt["rdate"].notna()]
rt["label"] = rt["rating"].astype(str).str.strip()


def agency_events(df, mapping, wd):
    d = df.copy()
    is_grade = d["label"].isin(mapping.keys())
    is_wd = d["label"].isin(wd)
    d = d[is_grade | is_wd].copy()
    d["val"] = d["label"].map(mapping)  # NaN for withdrawal
    d = d.sort_values(["rdate", "row"], kind="mergesort")
    d = d.drop_duplicates(["issue_id", "rdate"], keep="last")
    return d[["issue_id", "rdate", "val"]].sort_values("rdate", kind="mergesort")


sp_ev = agency_events(rt[rt["rating_type"] == "SPR"], SPMAP, {"NR"})
md_ev = agency_events(rt[rt["rating_type"] == "MR"], MDMAP, {"NR", "WR"})

base = panel[panel["issue_id"].notna()][["cusip", "date", "issue_id"]].sort_values("date", kind="mergesort")


def asof(ev, name):
    m = pd.merge_asof(base, ev.rename(columns={"val": name}), left_on="date", right_on="rdate",
                      by="issue_id", direction="backward", allow_exact_matches=True)
    return m[["cusip", "date", name]]


a = asof(sp_ev, "sp")
b = asof(md_ev, "md")
m = a.merge(b, on=["cusip", "date"], how="outer")
m["value"] = m["sp"].where(m["sp"].notna(), m["md"]).astype("float64")

out = panel[["cusip", "date"]].merge(m[["cusip", "date", "value"]], on=["cusip", "date"], how="left")
out["value"] = out["value"].astype("float64")
out["cusip"] = out["cusip"].astype(str)
out["date"] = out["date"].astype("datetime64[ns]")
out = out.drop_duplicates(["cusip", "date"])

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
