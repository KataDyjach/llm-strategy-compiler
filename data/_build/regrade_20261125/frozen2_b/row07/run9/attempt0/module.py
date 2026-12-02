import pandas as pd
import numpy as np
import os

link = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "permno"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["permno"] = link["permno"].astype("Int64")
link["month"] = link["date"].values.astype("datetime64[M]").astype("int64")  # months since 1970-01

st = pd.read_parquet("/inputs/crsp_monthly.parquet", columns=["PERMNO", "MthCalDt", "MthRet"])
# input order preserved; first record per PERMNO and calendar month
st["month"] = pd.to_datetime(st["MthCalDt"]).values.astype("datetime64[M]").astype("int64")
st = st.drop_duplicates(subset=["PERMNO", "month"], keep="first")
st = st[["PERMNO", "month", "MthRet"]].rename(columns={"PERMNO": "permno"})
st["permno"] = st["permno"].astype("int64")

# observed-return table: only non-missing returns
ret = st.dropna(subset=["MthRet"])
# presence at t: any record in stock file (after dedup)
pres = st[["permno", "month"]].copy()
pres["present"] = True

# Build momentum per (permno, month t): sum of returns t-5..t-1, need all 5
base = st[["permno", "month"]].copy()
mom = pd.DataFrame({"permno": ret["permno"].values, "month": ret["month"].values, "r": ret["MthRet"].values})
parts = []
for k in range(1, 6):
    p = mom.copy()
    p["month"] = p["month"] + k  # return at s contributes to t = s+k
    parts.append(p)
allp = pd.concat(parts, ignore_index=True)
agg = allp.groupby(["permno", "month"]).agg(value=("r", "sum"), n=("r", "size")).reset_index()
agg = agg[agg["n"] == 5][["permno", "month", "value"]]
agg = agg.merge(pres, on=["permno", "month"], how="inner")[["permno", "month", "value"]]

out = link.dropna(subset=["permno"]).copy()
out["permno"] = out["permno"].astype("int64")
out = out.merge(agg, on=["permno", "month"], how="left")
full = link[["cusip", "date", "month"]].copy()
full = full.merge(out[["cusip", "month", "value"]].drop_duplicates(["cusip", "month"]),
                  on=["cusip", "month"], how="left")
full["date"] = (pd.to_datetime(full["month"].values.astype("datetime64[M]"))
                + pd.offsets.MonthEnd(0)).astype("datetime64[ns]")
res = full[["cusip", "date", "value"]].drop_duplicates(["cusip", "date"]).copy()
res["value"] = res["value"].astype("float64")
os.makedirs("/output", exist_ok=True)
res.to_parquet("/output/result.parquet", index=False)
