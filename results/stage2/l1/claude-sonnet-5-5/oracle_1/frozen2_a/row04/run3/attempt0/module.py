import numpy as np
import pandas as pd

IN = "/inputs/"

def norm(s):
    return s.astype("string").str.strip().str.upper()

def mnum(dt):
    d = pd.to_datetime(dt)
    return (d.dt.year * 12 + d.dt.month - 1).astype("int64")

# ---------- annual accounts ----------
acols = ["GVKEY", "LINKPRIM", "datadate", "at", "ceq", "lt", "mib",
         "pstk", "pstkl", "pstkrv", "seq"]
ann = pd.read_parquet(IN + "ccm_annual.parquet", columns=acols)
ann["usd"] = 1.0

d1 = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=acols + ["curncd"])
fx = pd.read_parquet(IN + "fx_monthly.parquet")
fx = fx[fx["tocurm"].isin(["USD", "CAD"])]
fxp = fx.pivot_table(index="datadate", columns="tocurm", values="exratm", aggfunc="first")
fxp["usd_per_cad"] = fxp["USD"] / fxp["CAD"]
fxp = fxp[["usd_per_cad"]].dropna().reset_index()
fxp["m"] = mnum(fxp["datadate"])
fxp = fxp.sort_values("m").drop_duplicates("m", keep="last")
d1["m"] = mnum(d1["datadate"])
d1 = d1.sort_values("m")
d1 = pd.merge_asof(d1, fxp[["m", "usd_per_cad"]], on="m", direction="backward")
d1["usd"] = d1["usd_per_cad"]
d1 = d1.drop(columns=["m", "usd_per_cad", "curncd"])
ann = pd.concat([ann, d1], ignore_index=True)

# one record per gvkey-datadate: prefer primary links, coalesce missing items
pr = {"P": 0, "C": 1, "J": 2, "N": 3}
ann["pri"] = ann["LINKPRIM"].map(pr).fillna(9)
ann["src"] = (ann["usd"] != 1.0).astype(int)
ann = ann.sort_values(["GVKEY", "datadate", "pri"])
items = ["at", "ceq", "lt", "mib", "pstk", "pstkl", "pstkrv", "seq", "usd"]
ann = ann.groupby(["GVKEY", "datadate"], as_index=False)[items].first()

pref = ann["pstkrv"].fillna(ann["pstkl"]).fillna(ann["pstk"])
be = ann["seq"]
be = be.fillna(ann["ceq"] + pref.fillna(0.0).where(ann["ceq"].notna()))
be = be.fillna(ann["at"] - ann["lt"] - ann["mib"].fillna(0.0))
ann["be_usd"] = be * ann["usd"]
ann["avail"] = mnum(ann["datadate"]) + 6
ann = ann[["GVKEY", "avail", "be_usd"]].dropna(subset=["GVKEY"])
ann = ann.sort_values(["avail", "GVKEY"])
ann = ann.groupby(["GVKEY", "avail"], as_index=False).last()
ann = ann.sort_values("avail")

# ---------- bond panel ----------
lk = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
lk["cusip"] = norm(lk["cusip"])
lk["m"] = mnum(lk["date"])
eq = pd.read_parquet(IN + "supplied_equity.parquet", columns=["cusip", "date", "mcap"])
eq["cusip"] = norm(eq["cusip"])
eq["m"] = mnum(eq["date"])
lk = lk.drop_duplicates(["cusip", "m"])
eq = eq.drop_duplicates(["cusip", "m"])
df = lk[["cusip", "m", "gvkey"]].merge(eq[["cusip", "m", "mcap"]], on=["cusip", "m"], how="left")

# ---------- attach latest eligible annual record ----------
df["gv"] = df["gvkey"].astype("float64")
has = df["gv"].notna()
left = df[has].sort_values("m")
left = pd.merge_asof(left, ann.rename(columns={"GVKEY": "gv"}).assign(gv=lambda x: x["gv"].astype("float64")),
                     left_on="m", right_on="avail", by="gv", direction="backward")
ok = left["m"] < left["avail"] + 12
left["be_usd"] = left["be_usd"].where(ok)
df["be_usd"] = np.nan
df.loc[left.index if False else left.index, "be_usd"] = left["be_usd"].values if False else np.nan
res_be = pd.Series(left["be_usd"].values, index=left.index)
df.loc[res_be.index, "be_usd"] = res_be.values

mcap_m = df["mcap"] / 1000.0
val = df["be_usd"] / mcap_m.where(mcap_m > 0)
val = val.replace([np.inf, -np.inf], np.nan)

dates = (pd.to_datetime((df["m"] // 12).astype(str) + "-" + (df["m"] % 12 + 1).astype(str) + "-01")
         + pd.offsets.MonthEnd(0))
out = pd.DataFrame({"cusip": df["cusip"].astype(str), "date": dates.astype("datetime64[ns]"),
                    "value": val.astype("float64")})
out = out.drop_duplicates(["cusip", "date"])
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
