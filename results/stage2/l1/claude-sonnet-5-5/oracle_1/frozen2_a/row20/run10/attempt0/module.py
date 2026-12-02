import numpy as np
import pandas as pd

IN = "/inputs/"
OUT = "/output/result.parquet"

# ---------------- annual accounts ----------------
cols = ["GVKEY", "LINKPRIM", "datadate", "at", "ceq", "cogs", "dp", "pstk", "pstkl",
        "pstkrv", "revt", "sale", "seq", "xt", "sich", "sic"]
a1 = pd.read_parquet(IN + "ccm_annual.parquet", columns=cols)
a2 = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=cols)  # CAD; ratios are currency-free
ann = pd.concat([a1, a2], ignore_index=True)
ann = ann.rename(columns={"GVKEY": "gvkey"})
ann["gvkey"] = ann["gvkey"].astype("int64")
ann["datadate"] = pd.to_datetime(ann["datadate"])

# bank file: fill depreciation when missing
b = pd.concat([pd.read_parquet(IN + "ccm_bank.parquet", columns=["GVKEY", "datadate", "dp"]),
               pd.read_parquet(IN + "ccm_bank_d1.parquet", columns=["GVKEY", "datadate", "dp"])],
              ignore_index=True)
b = b.rename(columns={"GVKEY": "gvkey", "dp": "dp_bank"})
b["datadate"] = pd.to_datetime(b["datadate"])
b = b.dropna(subset=["dp_bank"]).groupby(["gvkey", "datadate"], as_index=False)["dp_bank"].first()

# resolve duplicate (gvkey, datadate) rows: most complete row first, then primary link,
# then coalesce remaining missing items from the other rows
valcols = ["at", "ceq", "cogs", "dp", "pstk", "pstkl", "pstkrv", "revt", "sale", "seq", "xt", "sich", "sic"]
ann["nn"] = ann[valcols].notna().sum(axis=1)
ann["prio"] = ann["LINKPRIM"].map({"P": 0, "C": 1, "J": 2, "N": 3}).fillna(4)
ann = ann.sort_values(["gvkey", "datadate", "nn", "prio"], ascending=[True, True, False, True])
ann = ann.groupby(["gvkey", "datadate"], as_index=False)[valcols].first()
ann = ann.merge(b, on=["gvkey", "datadate"], how="left")
ann["dp"] = ann["dp"].fillna(ann["dp_bank"])

sic = ann["sich"].where(ann["sich"].notna() & (ann["sich"] > 0), ann["sic"].astype(float))
fin = (sic >= 6000) & (sic <= 6999)

sales = ann["sale"].fillna(ann["revt"])
pref = ann["pstkrv"].fillna(ann["pstkl"]).fillna(ann["pstk"]).fillna(0.0)
eq = ann["seq"].fillna(ann["ceq"] + ann["pstk"].fillna(0.0)) - pref

nonfin_val = (sales - ann["cogs"]) / ann["at"].where(ann["at"] > 0)
fin_val = (sales - ann["xt"] + ann["dp"]) / eq.where(eq > 0)
ann["prof"] = np.where(fin, fin_val, nonfin_val)
ann["prof"] = ann["prof"].replace([np.inf, -np.inf], np.nan)

ann["start"] = ann["datadate"].dt.year * 12 + ann["datadate"].dt.month - 1 + 6
ann["end"] = ann["start"] + 11
ann = ann[["gvkey", "start", "end", "prof"]].sort_values("start")
# for equal start keep latest (only possible with odd data); sorted stable by datadate already
ann = ann.drop_duplicates(["gvkey", "start"], keep="last")

# ---------------- link ----------------
lk = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
lk["cusip"] = lk["cusip"].astype(str).str.strip().str.upper()
lk["date"] = pd.to_datetime(lk["date"]).astype("datetime64[ns]")
lk["date"] = lk["date"] + pd.offsets.MonthEnd(0)
lk["m"] = lk["date"].dt.year * 12 + lk["date"].dt.month - 1
lk = lk.drop_duplicates(["cusip", "date"], keep="first").reset_index(drop=True)

has = lk["gvkey"].notna()
left = lk.loc[has, ["cusip", "date", "m", "gvkey"]].copy()
left["gvkey"] = left["gvkey"].astype("int64")
left = left.sort_values("m")
mg = pd.merge_asof(left, ann.rename(columns={"start": "m"}).assign(start=lambda d: d["m"]),
                   on="m", by="gvkey", direction="backward")
mg["value"] = np.where(mg["m"] <= mg["end"], mg["prof"], np.nan)

res = lk[["cusip", "date"]].merge(mg[["cusip", "date", "value"]], on=["cusip", "date"], how="left")
res["value"] = res["value"].astype("float64")
res["date"] = res["date"].astype("datetime64[ns]")
import os
os.makedirs("/output", exist_ok=True)
res.to_parquet(OUT, index=False)
