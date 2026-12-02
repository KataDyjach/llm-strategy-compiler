import numpy as np
import pandas as pd

IN = "/inputs/"


def mon_from_ts(s):
    s = pd.to_datetime(s)
    return (s.dt.year * 12 + s.dt.month - 1).astype("int64")


# ---------------- bonds: link + equity ----------------
link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey", "permno", "permco"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["mon"] = mon_from_ts(link["date"])
link = link.drop_duplicates(["cusip", "mon"])

eq = pd.read_parquet(IN + "supplied_equity.parquet", columns=["cusip", "date", "mcap"])
eq["cusip"] = eq["cusip"].astype(str).str.strip().str.upper()
eq["mon"] = mon_from_ts(eq["date"])
eq["date"] = pd.to_datetime(eq["date"]).astype("datetime64[ns]")
eq = eq.drop_duplicates(["cusip", "mon"])

b = eq.merge(link[["cusip", "mon", "gvkey", "permno", "permco"]], on=["cusip", "mon"], how="left")
b["gvkey"] = b["gvkey"].astype("Float64").astype("float64")
b["permno"] = b["permno"].astype("Float64").astype("float64")
b["permco"] = b["permco"].astype("Float64").astype("float64")
b.loc[b["mcap"] <= 0, "mcap"] = np.nan

# company-level market cap (sum across share classes / permnos of a permco)
h = b.loc[b["permco"].notna() & b["permno"].notna() & b["mcap"].notna(),
          ["permco", "permno", "mon", "mcap"]].drop_duplicates(["permco", "permno", "mon"])
g = h.groupby(["permco", "mon"])["mcap"]
cnt = g.transform("size")
multi = h[cnt > 1]
if len(multi) > 0:
    mx = multi.groupby(["permco", "mon"])["mcap"].agg(["min", "max"])
    same_frac = np.isclose(mx["min"], mx["max"], rtol=1e-9).mean()
else:
    same_frac = 0.0
agg = "max" if same_frac > 0.9 else "sum"
comp = h.groupby(["permco", "mon"])["mcap"].agg(agg).rename("comp_mcap").reset_index()
b = b.merge(comp, on=["permco", "mon"], how="left")
b["mc"] = b["comp_mcap"].where(b["permco"].notna(), b["mcap"])
b["mc"] = b["mc"].fillna(b["mcap"])
b["mc_musd"] = b["mc"] / 1000.0

# ---------------- annual accounts ----------------
cols = ["GVKEY", "LINKPRIM", "datadate", "at", "ceq", "lt", "mib", "pstk", "pstkl", "pstkrv", "seq"]
a1 = pd.read_parquet(IN + "ccm_annual.parquet", columns=cols)
a1["curncd"] = "USD"
a2 = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=cols)
a2["curncd"] = "CAD"
a = pd.concat([a1, a2], ignore_index=True)
a["dmon"] = mon_from_ts(a["datadate"])

# book equity including preferred
pref = a["pstk"].copy()
pref = pref.fillna(a["pstkrv"]).fillna(a["pstkl"]).fillna(0.0)
be1 = a["seq"]
be2 = a["ceq"] + pref
be3 = a["at"] - a["lt"] - a["mib"].fillna(0.0)
a["be"] = be1.fillna(be2).fillna(be3)

# fx to USD
fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
fx["mon"] = mon_from_ts(fx["datadate"])
fx = fx[fx["tocurm"].isin(["USD", "CAD"])]
fxp = fx.groupby(["mon", "tocurm"])["exratm"].last().unstack()
allm = np.arange(fxp.index.min(), fxp.index.max() + 1)
fxp = fxp.reindex(allm).ffill()
usd_per_cad = (fxp["USD"] / fxp["CAD"]).rename("fxr")
a = a.merge(usd_per_cad, left_on="dmon", right_index=True, how="left")
a["fxr"] = np.where(a["curncd"] == "USD", 1.0, a["fxr"])
a["be_usd"] = a["be"] * a["fxr"]

# resolve duplicates: prefer primary link, then first non-missing BE
prio = {"P": 0, "C": 1, "J": 2, "N": 3}
a["prio"] = a["LINKPRIM"].map(prio).fillna(4)
a = a[a["be_usd"].notna()].sort_values(["GVKEY", "dmon", "prio"])
a = a.drop_duplicates(["GVKEY", "dmon"])[["GVKEY", "dmon", "be_usd"]]

# expand: usable months dmon+6 .. dmon+17 ; latest fiscal year wins
parts = []
for k in range(6, 18):
    t = a.copy()
    t["mon"] = t["dmon"] + k
    parts.append(t)
ex = pd.concat(parts, ignore_index=True)
ex = ex.sort_values(["GVKEY", "mon", "dmon"]).drop_duplicates(["GVKEY", "mon"], keep="last")
ex = ex.rename(columns={"GVKEY": "gvkey"})
ex["gvkey"] = ex["gvkey"].astype("float64")

b = b.merge(ex[["gvkey", "mon", "be_usd"]], on=["gvkey", "mon"], how="left")
val = b["be_usd"] / b["mc_musd"]
val = val.where(np.isfinite(val))
val[b["gvkey"].isna()] = np.nan

out = pd.DataFrame({"cusip": b["cusip"].astype(str), "date": b["date"].astype("datetime64[ns]"),
                    "value": val.astype("float64")})
out = out.drop_duplicates(["cusip", "date"])
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
