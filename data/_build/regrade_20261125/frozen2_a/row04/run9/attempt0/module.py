import numpy as np
import pandas as pd

IN = "/inputs/"

# ---------------- bond panel: link + equity ----------------
link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey", "permno", "permco"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["m"] = link["date"].dt.year * 12 + link["date"].dt.month - 1

eq = pd.read_parquet(IN + "supplied_equity.parquet", columns=["cusip", "date", "mcap"])
eq["cusip"] = eq["cusip"].astype(str).str.strip().str.upper()
eq["m"] = eq["date"].dt.year * 12 + eq["date"].dt.month - 1
eq = eq.drop(columns="date").drop_duplicates(["cusip", "m"])

df = link.drop(columns="date").merge(eq, on=["cusip", "m"], how="left")
df = df.drop_duplicates(["cusip", "m"]).reset_index(drop=True)

# ---------------- company market cap ----------------
# company level: sum over distinct share classes (permno) of a permco, unless the
# supplied value is already identical across them (company-level value).
d = df.loc[df["permco"].notna() & df["permno"].notna() & df["mcap"].notna(),
           ["permco", "permno", "m", "mcap"]].drop_duplicates(["permco", "permno", "m"])
g = d.groupby(["permco", "m"])["mcap"]
agg = pd.DataFrame({"nun": g.nunique(), "first": g.first(), "sum": g.sum()}).reset_index()
agg["co_mcap"] = np.where(agg["nun"] <= 1, agg["first"], agg["sum"])
agg["permco"] = agg["permco"].astype("int64")
df["permco_i"] = df["permco"].astype("float64")
agg["permco_i"] = agg["permco"].astype("float64")
df = df.merge(agg[["permco_i", "m", "co_mcap"]], on=["permco_i", "m"], how="left")
df["mc"] = np.where(df["co_mcap"].notna(), df["co_mcap"], df["mcap"])
df["mc_musd"] = df["mc"] / 1000.0  # thousands USD -> millions USD

# ---------------- annual accounts ----------------
cols = ["GVKEY", "LINKPRIM", "datadate", "at", "ceq", "lt", "mib", "pstk", "seq"]
a1 = pd.read_parquet(IN + "ccm_annual.parquet", columns=cols)
a1["curncd"] = "USD"
a2 = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=cols)
a2["curncd"] = "CAD"
acc = pd.concat([a1, a2], ignore_index=True)

seq = acc["seq"]
alt1 = acc["ceq"] + acc["pstk"].fillna(0)
alt2 = acc["at"] - acc["lt"] - acc["mib"].fillna(0)
acc["be"] = seq.where(seq.notna(), alt1.where(acc["ceq"].notna(), alt2))

# FX to USD
fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
fx = fx[fx["tocurm"].isin(["USD", "CAD"])]
fx["m"] = pd.to_datetime(fx["datadate"]).dt.year * 12 + pd.to_datetime(fx["datadate"]).dt.month - 1
fxw = fx.pivot_table(index="m", columns="tocurm", values="exratm", aggfunc="last")
fxw["usd_per_cad"] = fxw["USD"] / fxw["CAD"]
fxw = fxw[["usd_per_cad"]].reset_index()

acc["dd"] = pd.to_datetime(acc["datadate"])
acc["dm"] = acc["dd"].dt.year * 12 + acc["dd"].dt.month - 1
acc = acc.merge(fxw, left_on="dm", right_on="m", how="left").drop(columns="m")
is_cad = acc["curncd"] == "CAD"
acc["be_usd"] = np.where(is_cad, acc["be"] * acc["usd_per_cad"], acc["be"])

# dedupe gvkey-datadate: prefer rows with a value, then primary link
prio = {"P": 0, "C": 1, "J": 2, "N": 3}
acc["pr"] = acc["LINKPRIM"].map(prio).fillna(4)
acc["has"] = acc["be_usd"].notna().astype(int)
acc = acc.sort_values(["GVKEY", "dm", "has", "pr"], ascending=[True, True, False, True])
acc = acc.drop_duplicates(["GVKEY", "dm"])
acc = acc[["GVKEY", "dm", "be_usd"]].copy()
acc["start"] = acc["dm"] + 6
acc["end"] = acc["dm"] + 17
acc = acc.sort_values("start")

# ---------------- match accounts to bond-months ----------------
valid = df["gvkey"].notna()
left = df.loc[valid, ["gvkey", "m"]].copy()
left["gvkey"] = left["gvkey"].astype("int64")
left["idx"] = left.index
left = left.sort_values("m")
mg = pd.merge_asof(left, acc.rename(columns={"GVKEY": "gvkey"}), left_on="m", right_on="start",
                   by="gvkey", direction="backward")
mg = mg.set_index("idx")
ok = mg["m"] <= mg["end"]
be = mg["be_usd"].where(ok)
df["be"] = np.nan
df.loc[be.index, "be"] = be.values

val = df["be"] / df["mc_musd"]
val = val.where(df["mc_musd"] > 0)
val = val.replace([np.inf, -np.inf], np.nan)

date = pd.to_datetime(
    pd.DataFrame({"year": df["m"] // 12, "month": df["m"] % 12 + 1, "day": 1})
) + pd.offsets.MonthEnd(0)

out = pd.DataFrame({"cusip": df["cusip"].astype(str), "date": date.values.astype("datetime64[ns]"),
                    "value": val.astype("float64").values})
out = out.drop_duplicates(["cusip", "date"])

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
