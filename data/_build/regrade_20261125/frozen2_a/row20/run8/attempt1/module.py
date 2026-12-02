import numpy as np
import pandas as pd

IN = "/inputs/"

# ---------------- link ----------------
link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["date"] = pd.to_datetime(link["date"]).astype("datetime64[ns]")
link["mend"] = link["date"] + pd.offsets.MonthEnd(0)
link["midx"] = (link["mend"].dt.year.astype("int64") * 12
                + link["mend"].dt.month.astype("int64") - 1).astype("int64")
link["gvkey"] = pd.to_numeric(link["gvkey"], errors="coerce")
link = link.drop_duplicates(["cusip", "mend"], keep="first").reset_index(drop=True)

# ---------------- annual accounts ----------------
acols = ["GVKEY", "LINKPRIM", "datadate", "at", "cogs", "dp", "pstk", "pstkl",
         "pstkrv", "revt", "sale", "seq", "ceq", "xt", "sich", "sic"]
a1 = pd.read_parquet(IN + "ccm_annual.parquet", columns=acols)
a2 = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=acols)
ann = pd.concat([a1, a2], ignore_index=True)
prio = {"P": 0, "C": 1, "J": 2, "N": 3}
ann["_p"] = ann["LINKPRIM"].map(prio).fillna(4)
ann = ann.sort_values(["GVKEY", "datadate", "_p"], kind="mergesort")
ann = ann.drop(columns=["LINKPRIM", "_p"])
# coalesce duplicate rows: first non-missing value per item
ann = ann.groupby(["GVKEY", "datadate"], as_index=False).first()

# bank items
bcols = ["GVKEY", "datadate", "dp", "tcoe", "tcor"]
b = pd.concat([pd.read_parquet(IN + "ccm_bank.parquet", columns=bcols),
               pd.read_parquet(IN + "ccm_bank_d1.parquet", columns=bcols)], ignore_index=True)
b = b.groupby(["GVKEY", "datadate"], as_index=False).first()
b = b.rename(columns={"dp": "dp_b"})
ann = ann.merge(b, on=["GVKEY", "datadate"], how="left")

# financial flag
sic = ann["sich"].where(ann["sich"].notna() & (ann["sich"] > 0), ann["sic"].astype(float))
fin = (sic >= 6000) & (sic <= 6999)

# nonfinancial profitability
den_nf = ann["at"].where(ann["at"] > 0)
p_nf = (ann["sale"] - ann["cogs"]) / den_nf

# financial profitability
pref = ann["pstkrv"].fillna(ann["pstkl"]).fillna(ann["pstk"]).fillna(0.0)
eq = (ann["seq"] - pref).where(ann["seq"].notna(), ann["ceq"])
eq = eq.where(eq > 0)
sales_f = ann["sale"].fillna(ann["revt"]).fillna(ann["tcor"])
exp_f = ann["xt"].fillna(ann["tcoe"])
dp_f = ann["dp"].fillna(ann["dp_b"])
p_f = (sales_f - exp_f + dp_f) / eq

ann["prof"] = np.where(fin, p_f, p_nf)
ann["prof"] = ann["prof"].replace([np.inf, -np.inf], np.nan)

dd = pd.to_datetime(ann["datadate"])
ann["start"] = (dd.dt.year.astype("int64") * 12 + dd.dt.month.astype("int64") - 1 + 6).astype("int64")
rec = ann[["GVKEY", "start", "prof"]].copy()
rec["end"] = (rec["start"] + 11).astype("int64")
rec = rec.rename(columns={"GVKEY": "gvkey"})
rec["gvkey"] = rec["gvkey"].astype("int64")
rec = rec.sort_values("start", kind="mergesort").reset_index(drop=True)

# ---------------- as-of merge ----------------
obs = link.loc[link["gvkey"].notna(), ["gvkey", "midx"]].copy()
obs["gvkey"] = obs["gvkey"].astype("int64")
obs["midx"] = obs["midx"].astype("int64")
obs["_row"] = obs.index
obs = obs.sort_values("midx", kind="mergesort")
m = pd.merge_asof(obs, rec, left_on="midx", right_on="start", by="gvkey",
                  direction="backward")
m["val"] = np.where(m["midx"] <= m["end"], m["prof"], np.nan)
m = m.set_index("_row")["val"]

link["value"] = np.nan
link.loc[m.index, "value"] = m.values

out = pd.DataFrame({
    "cusip": link["cusip"].astype(str),
    "date": link["mend"].astype("datetime64[ns]"),
    "value": link["value"].astype("float64"),
})
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
