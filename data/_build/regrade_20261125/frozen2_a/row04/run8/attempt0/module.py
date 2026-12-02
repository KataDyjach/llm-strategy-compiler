import numpy as np
import pandas as pd
import os

IN = "/inputs/"
os.makedirs("/output", exist_ok=True)

# ---------------- bond panel / link / equity ----------------
link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["t"] = link["date"].dt.year * 12 + link["date"].dt.month - 1
link["date"] = (link["date"] + pd.offsets.MonthEnd(0)).astype("datetime64[ns]")
link = link.drop_duplicates(["cusip", "t"])

eq = pd.read_parquet(IN + "supplied_equity.parquet", columns=["cusip", "date", "mcap"])
eq["cusip"] = eq["cusip"].astype(str).str.strip().str.upper()
eq["t"] = eq["date"].dt.year * 12 + eq["date"].dt.month - 1
eq = eq.drop_duplicates(["cusip", "t"])[["cusip", "t", "mcap"]]

# ---------------- annual accounts ----------------
cols = ["GVKEY", "LINKPRIM", "datadate", "at", "ceq", "lt", "mib", "pstk", "pstkl", "pstkrv", "seq"]
a_us = pd.read_parquet(IN + "ccm_annual.parquet", columns=cols)
a_us["cur"] = "USD"
a_ca = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=cols)
a_ca["cur"] = "CAD"
ann = pd.concat([a_us, a_ca], ignore_index=True)

prio = {"P": 0, "C": 1, "J": 2, "N": 3}
ann["pr"] = ann["LINKPRIM"].map(prio).fillna(4)
ann = ann.sort_values(["GVKEY", "datadate", "cur", "pr"], kind="mergesort")
val_cols = ["at", "ceq", "lt", "mib", "pstk", "pstkl", "pstkrv", "seq"]
ann = ann.groupby(["GVKEY", "datadate", "cur"], as_index=False)[val_cols].first()

# book equity including preferred stock
pref = ann["pstk"].fillna(ann["pstkrv"]).fillna(ann["pstkl"])
be = ann["seq"].copy()
be2 = ann["ceq"] + pref
be = be.fillna(be2)
be3 = ann["at"] - ann["lt"] - ann["mib"].fillna(0.0)
be = be.fillna(be3)
ann["be"] = be

# FX to USD
fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
fx = fx[fx["tocurm"].isin(["USD", "CAD"])].copy()
fx["ym"] = fx["datadate"].str[:7]
fx = fx.drop_duplicates(["ym", "tocurm"]).pivot(index="ym", columns="tocurm", values="exratm")
fxf = (fx["USD"] / fx["CAD"]).rename("cad2usd").reset_index()

ann["ym"] = ann["datadate"].str[:7]
ann = ann.merge(fxf, on="ym", how="left")
ann["be_usd"] = np.where(ann["cur"] == "USD", ann["be"], ann["be"] * ann["cad2usd"])
dd = pd.to_datetime(ann["datadate"])
ann["s"] = dd.dt.year * 12 + dd.dt.month - 1 + 6   # first usable month
ann = ann[["GVKEY", "s", "datadate", "be_usd"]].dropna(subset=["s"])
ann = ann.sort_values(["s", "datadate"]).drop_duplicates(["GVKEY", "s"], keep="last")
ann = ann.rename(columns={"GVKEY": "gvkey"})
ann["gvkey"] = ann["gvkey"].astype("int64")

# ---------------- merge as-of ----------------
df = link.merge(eq, on=["cusip", "t"], how="left")
has = df["gvkey"].notna()
left = df.loc[has, ["cusip", "t", "gvkey"]].copy()
left["gvkey"] = left["gvkey"].astype("int64")
left = left.sort_values("t")
right = ann.sort_values("s")
m = pd.merge_asof(left, right[["gvkey", "s", "be_usd"]], left_on="t", right_on="s",
                  by="gvkey", direction="backward")
m.loc[m["t"] > m["s"] + 11, "be_usd"] = np.nan
df["be_usd"] = np.nan
df.loc[m.index if False else has[has].index, "be_usd"] = np.nan
m = m.set_index(["cusip", "t"])["be_usd"]
m = m[~m.index.duplicated()]
key = pd.MultiIndex.from_frame(df[["cusip", "t"]])
df["be_usd"] = m.reindex(key).to_numpy()

mv = df["mcap"] / 1000.0
mv = mv.where(mv > 0)
df["value"] = (df["be_usd"] / mv).astype("float64")
df.loc[~np.isfinite(df["value"]), "value"] = np.nan

out = df[["cusip", "date", "value"]].copy()
out["cusip"] = out["cusip"].astype(str)
out.to_parquet("/output/result.parquet", index=False)
