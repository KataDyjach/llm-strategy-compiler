import pandas as pd
import numpy as np

SP = ["AAA","AA+","AA","AA-","A+","A","A-","BBB+","BBB","BBB-","BB+","BB","BB-",
      "B+","B","B-","CCC+","CCC","CCC-","CC","C","D"]
MD = ["Aaa","Aa1","Aa2","Aa3","A1","A2","A3","Baa1","Baa2","Baa3","Ba1","Ba2","Ba3",
      "B1","B2","B3","Caa1","Caa2","Caa3","Ca","C","D"]
SPMAP = {k: float(i + 1) for i, k in enumerate(SP)}
MDMAP = {k: float(i + 1) for i, k in enumerate(MD)}


def main():
    panel = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date"])
    panel["cusip"] = panel["cusip"].astype(object).astype(str)
    panel["key"] = panel["cusip"].str.strip().str.upper()
    panel["date"] = pd.to_datetime(panel["date"]).astype("datetime64[ns]")
    panel = panel.drop_duplicates(["cusip", "date"]).reset_index(drop=True)

    iss = pd.read_parquet("/inputs/fisd_issue.parquet", columns=["complete_cusip", "issue_id"])
    iss = iss[iss["complete_cusip"].notna()].copy()
    iss["key"] = iss["complete_cusip"].astype(str).str.strip().str.upper()
    iss = iss.drop_duplicates("key", keep="first")[["key", "issue_id"]]

    panel = panel.merge(iss, on="key", how="left")
    panel["rid"] = np.arange(len(panel))

    rt = pd.read_parquet("/inputs/fisd_ratings.parquet")
    rt["row"] = np.arange(len(rt))
    rt = rt[rt["issue_id"].notna() & rt["rating"].notna() & rt["rating_type"].notna()]
    rt = rt[rt["issue_id"].isin(panel["issue_id"].dropna().unique())]
    rt["rating_type"] = rt["rating_type"].astype(str).str.strip()
    rt["lab"] = rt["rating"].astype(str).str.strip()
    rt["d"] = pd.to_datetime(rt["rating_date"], errors="coerce").astype("datetime64[ns]")
    rt = rt[rt["d"].notna()]

    base = panel[panel["issue_id"].notna()][["rid", "issue_id", "date"]].copy()
    base = base.sort_values("date")

    def agency(code, mapping, wd):
        r = rt[rt["rating_type"] == code].copy()
        lab = r["lab"]
        if code == "SPR":
            lab = lab.str.upper()
        val = lab.map(mapping)
        iswd = lab.isin(wd)
        r["val"] = val
        r = r[val.notna() | iswd]  # eligible: supported grade or withdrawal
        r = r.sort_values(["d", "row"], kind="mergesort")
        r = r.drop_duplicates(["issue_id", "d"], keep="last")
        r = r[["issue_id", "d", "val"]].sort_values("d")
        m = pd.merge_asof(base, r, left_on="date", right_on="d", by="issue_id",
                          direction="backward")
        return m.set_index("rid")["val"]

    sp = agency("SPR", SPMAP, {"NR"})
    md = agency("MR", MDMAP, {"NR", "WR"})

    panel["sp"] = panel["rid"].map(sp)
    panel["md"] = panel["rid"].map(md)
    panel["value"] = panel["sp"].where(panel["sp"].notna(), panel["md"]).astype("float64")

    out = panel[["cusip", "date", "value"]].copy()
    out["cusip"] = out["cusip"].astype(str)
    import os
    os.makedirs("/output", exist_ok=True)
    out.to_parquet("/output/result.parquet", index=False)


main()
