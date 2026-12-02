import pandas as pd, numpy as np, os

cols = ["GVKEY", "fyear", "datadate", "cogs", "xt", "revt", "ebitda"]

def load(path):
    d = pd.read_parquet(path, columns=cols)
    d["order"] = np.arange(len(d))
    return d

def combine(d):
    d = d.copy()
    d["datadate"] = pd.to_datetime(d["datadate"])
    d["pri"] = np.where(d["cogs"].notna(), 0, np.where(d["xt"].notna(), 1, 2))
    d = d.sort_values(["GVKEY", "fyear", "pri", "datadate", "order"], kind="mergesort")
    g = d.groupby(["GVKEY", "fyear"], sort=False)
    out = g[["revt", "ebitda"]].first()   # first observed value per item
    out["datadate"] = g["datadate"].max()
    return out.reset_index()

main = load("/inputs/ccm_annual.parquet")
d1 = load("/inputs/ccm_annual_d1.parquet")
d1keys = set(d1["GVKEY"].unique())
main = main[~main["GVKEY"].isin(d1keys)]
ann = pd.concat([combine(main), combine(d1)], ignore_index=True)

ann["avail"] = ann["datadate"].dt.year * 12 + ann["datadate"].dt.month - 1 + 6
ann["val"] = np.where(ann["ebitda"] > 0, (ann["revt"] - ann["ebitda"]) / ann["ebitda"], np.nan)
ann = ann.dropna(subset=["avail"])
ann = ann.sort_values(["GVKEY", "avail", "fyear"])
ann = ann.drop_duplicates(["GVKEY", "avail"], keep="last")
ann = ann[["GVKEY", "avail", "val"]].rename(columns={"GVKEY": "gvkey"})
ann["gvkey"] = ann["gvkey"].astype("int64")
ann["avail"] = ann["avail"].astype("int64")
ann["avail_k"] = ann["avail"]

lk = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "gvkey"])
lk["cusip"] = lk["cusip"].astype(str).str.strip().str.upper()
lk["date"] = pd.to_datetime(lk["date"])
lk["m"] = (lk["date"].dt.year * 12 + lk["date"].dt.month - 1).astype("int64")
lk = lk.drop_duplicates(["cusip", "m"]).reset_index(drop=True)
lk["idx"] = np.arange(len(lk))

has = lk[lk["gvkey"].notna()].copy()
has["gvkey"] = has["gvkey"].astype("int64")
has = has.sort_values("m")
ann = ann.sort_values("avail")
mg = pd.merge_asof(has, ann, left_on="m", right_on="avail", by="gvkey", direction="backward")
mg.loc[(mg["m"] - mg["avail"]) > 11, "val"] = np.nan
lk["value"] = np.nan
lk.loc[mg["idx"].values, "value"] = mg["val"].values

lk["date"] = (lk["date"].dt.to_period("M").dt.to_timestamp("M")).astype("datetime64[ns]")
res = lk[["cusip", "date", "value"]].copy()
res["value"] = res["value"].astype("float64")
os.makedirs("/output", exist_ok=True)
res.to_parquet("/output/result.parquet", index=False)
