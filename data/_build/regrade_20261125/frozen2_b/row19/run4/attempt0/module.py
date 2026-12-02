import pandas as pd
import numpy as np

INP = "/inputs/"

# ---------- annual accounts ----------
cols = ["GVKEY", "datadate", "fyear", "cogs", "xt", "revt", "ebitda"]
main = pd.read_parquet(INP + "ccm_annual.parquet", columns=cols)
d1 = pd.read_parquet(INP + "ccm_annual_d1.parquet", columns=cols)

main["_ord"] = np.arange(len(main))
d1["_ord"] = np.arange(len(d1))
d1_keys = set(d1["GVKEY"].unique())
main = main[~main["GVKEY"].isin(d1_keys)]
ann = pd.concat([main, d1], ignore_index=True)
ann["datadate"] = pd.to_datetime(ann["datadate"]).astype("datetime64[ns]")

ann["_prio"] = np.where(ann["cogs"].notna(), 0, np.where(ann["xt"].notna(), 1, 2))
ann = ann.sort_values(["GVKEY", "fyear", "_prio", "datadate", "_ord"], kind="mergesort")

g = ann.groupby(["GVKEY", "fyear"], sort=False)
comb = g[["revt", "ebitda"]].first()          # first observed (non-null) value per item
comb["datadate"] = g["datadate"].max()
comb = comb.reset_index()

comb["start"] = comb["datadate"].dt.to_period("M") + 6
comb["start_i"] = comb["start"].astype("int64") if False else comb["start"].map(lambda p: p.ordinal)
comb["val"] = np.where(comb["ebitda"] > 0, (comb["revt"] - comb["ebitda"]) / comb["ebitda"], np.nan)
comb.loc[comb["revt"].isna(), "val"] = np.nan

# expand to months: each record usable for 12 months
rep = comb[["GVKEY", "fyear", "start_i", "val"]].copy()
frames = []
for k in range(12):
    f = rep.copy()
    f["m"] = f["start_i"] + k
    frames.append(f)
exp = pd.concat(frames, ignore_index=True)
exp = exp.sort_values(["GVKEY", "m", "start_i", "fyear"], kind="mergesort")
exp = exp.drop_duplicates(["GVKEY", "m"], keep="last")[["GVKEY", "m", "val"]]

# ---------- link ----------
link = pd.read_parquet(INP + "link.parquet", columns=["cusip", "date", "gvkey"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
d = pd.to_datetime(link["date"])
per = d.dt.to_period("M")
link["m"] = per.map(lambda p: p.ordinal) if False else (d.dt.year * 12 + d.dt.month - 1 - (1970 * 12))
link["date_out"] = (per.dt.to_timestamp(how="end")).dt.normalize().astype("datetime64[ns]")
link["gvkey"] = link["gvkey"].astype("Int64")

# Period ordinal: months since 1970-01
exp["m"] = exp["m"].astype("int64")
link["m"] = link["m"].astype("int64")

link = link.dropna(subset=["gvkey"]).assign(GVKEY=lambda x: x["gvkey"].astype("int64")).join(
    pd.Series(dtype=float, name="_x"), how="left") if False else link
lk = link.copy()
lk["GVKEY"] = lk["gvkey"].astype("float64")
res = lk.merge(exp.assign(GVKEY=exp["GVKEY"].astype("float64")),
               on=["GVKEY", "m"], how="left")
out = pd.DataFrame({
    "cusip": res["cusip"].astype(str),
    "date": res["date_out"].astype("datetime64[ns]"),
    "value": res["val"].astype("float64"),
})
out = out.drop_duplicates(["cusip", "date"], keep="first")

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
