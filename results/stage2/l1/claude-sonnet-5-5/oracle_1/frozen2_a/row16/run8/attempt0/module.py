import numpy as np
import pandas as pd

IN = "/inputs/"


def mnum(s):
    return (s.dt.year * 12 + s.dt.month - 1).astype("int64")


def norm_cusip(s):
    return s.astype(str).str.strip().str.upper()


# ---------------- bonds: link + equity ----------------
link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey", "permno", "permco"])
link["cusip"] = norm_cusip(link["cusip"])
link["m"] = mnum(pd.to_datetime(link["date"]))
eq = pd.read_parquet(IN + "supplied_equity.parquet", columns=["cusip", "date", "mcap"])
eq["cusip"] = norm_cusip(eq["cusip"])
eq["m"] = mnum(pd.to_datetime(eq["date"]))
eq = eq.drop_duplicates(["cusip", "m"])
link = link.drop_duplicates(["cusip", "m"])

b = link.merge(eq[["cusip", "m", "mcap"]], on=["cusip", "m"], how="left")
b["gvkey"] = b["gvkey"].astype("Int64")
b["permno"] = b["permno"].astype("Int64")
b["permco"] = b["permco"].astype("Int64")
b.loc[b["mcap"] <= 0, "mcap"] = np.nan

# company-level equity: sum over distinct permnos within permco-month
has = b["permco"].notna() & b["permno"].notna()
u = b.loc[has & b["mcap"].notna(), ["m", "permco", "permno", "mcap"]].drop_duplicates(["m", "permco", "permno"])
comp = u.groupby(["m", "permco"], as_index=False)["mcap"].sum().rename(columns={"mcap": "E_comp"})
b = b.merge(comp, on=["m", "permco"], how="left")
b["E"] = b["E_comp"].where(b["permco"].notna(), b["mcap"])
b["E"] = b["E"] / 1000.0  # thousands -> millions USD

# ---------------- annual accounts ----------------
cols = ["GVKEY", "LINKPRIM", "LINKDT", "LINKENDDT", "datadate", "fyear",
        "che", "dlc", "dltt", "invt", "mib", "pstk", "pstkl", "pstkrv"]
a1 = pd.read_parquet(IN + "ccm_annual.parquet", columns=cols)
a1["cur"] = "USD"
a2 = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=cols + ["curncd"])
a2["cur"] = a2["curncd"].fillna("CAD")
a2 = a2.drop(columns="curncd")
a = pd.concat([a1, a2], ignore_index=True)

a["dd"] = pd.to_datetime(a["datadate"])
a["ldt"] = pd.to_datetime(a["LINKDT"], errors="coerce")
a["lend"] = pd.to_datetime(a["LINKENDDT"].where(a["LINKENDDT"] != "E"), errors="coerce")
a["valid"] = ((a["ldt"].isna() | (a["ldt"] <= a["dd"])) &
              (a["lend"].isna() | (a["lend"] >= a["dd"]))).astype(int)
a["prank"] = a["LINKPRIM"].map({"P": 0, "C": 1, "J": 2, "N": 3}).fillna(4)
num = ["che", "dlc", "dltt", "invt", "mib", "pstk", "pstkl", "pstkrv"]
a["nn"] = a[num].notna().sum(axis=1)
a = a.sort_values(["GVKEY", "dd", "valid", "prank", "nn"], ascending=[True, True, False, True, False])
a = a.drop_duplicates(["GVKEY", "dd"], keep="first").copy()

# FX to USD
fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
fx = fx[fx["tocurm"].isin(["USD", "CAD"])].copy()
fx["dd"] = pd.to_datetime(fx["datadate"])
fx = fx.drop_duplicates(["dd", "tocurm"]).pivot(index="dd", columns="tocurm", values="exratm").sort_index()
fx["cad_usd"] = fx["USD"] / fx["CAD"]
fx["cad_usd"] = fx["cad_usd"].ffill(limit=3)
a["dd_me"] = a["dd"] + pd.offsets.MonthEnd(0)
rate = a["dd_me"].map(fx["cad_usd"])
a["fxr"] = np.where(a["cur"] == "USD", 1.0, rate)
a.loc[(a["cur"] != "USD") & (a["cur"] != "CAD"), "fxr"] = np.nan

pref = a["pstkrv"].fillna(a["pstkl"]).fillna(a["pstk"]).fillna(0.0)
debt = a["dlc"].fillna(0.0) + a["dltt"].fillna(0.0)
debt = debt.where(a["dlc"].notna() | a["dltt"].notna())
a["net"] = (debt + a["mib"].fillna(0.0) + pref - a["che"] - a["invt"].fillna(0.0)) * a["fxr"]
a["first"] = mnum(a["dd"]) + 6
a = a[["GVKEY", "first", "net"]].sort_values("first")
a = a.rename(columns={"GVKEY": "gvkey"})
a["gvkey"] = a["gvkey"].astype("int64")

# ---------------- match latest eligible annual record ----------------
bb = b[b["gvkey"].notna()][["cusip", "m", "gvkey", "E"]].copy()
bb["gvkey"] = bb["gvkey"].astype("int64")
bb = bb.sort_values("m")
mg = pd.merge_asof(bb, a, left_on="m", right_on="first", by="gvkey", direction="backward")
ok = mg["first"].notna() & (mg["m"] <= mg["first"] + 11)
mg["value"] = np.where(ok & (mg["E"] > 0), (mg["E"] + mg["net"]) / mg["E"], np.nan)

out = b[["cusip", "m"]].merge(mg[["cusip", "m", "value"]], on=["cusip", "m"], how="left")
out["date"] = (pd.to_datetime((out["m"] // 12).astype(str) + "-" + (out["m"] % 12 + 1).astype(str) + "-01")
               + pd.offsets.MonthEnd(0)).astype("datetime64[ns]")
out["value"] = out["value"].astype("float64")
out["value"] = out["value"].replace([np.inf, -np.inf], np.nan)
out = out[["cusip", "date", "value"]].drop_duplicates(["cusip", "date"])

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
