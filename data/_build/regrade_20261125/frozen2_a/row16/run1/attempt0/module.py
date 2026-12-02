import numpy as np
import pandas as pd

IN = "/inputs/"
OUT = "/output/result.parquet"

def norm_cusip(s):
    return s.astype("string").str.strip().str.upper()

# ---------------- link & equity ----------------
link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey", "permno", "permco"])
link["cusip"] = norm_cusip(link["cusip"])
link["m"] = pd.to_datetime(link["date"]).dt.to_period("M")
link = link.drop_duplicates(["cusip", "m"])

eq = pd.read_parquet(IN + "supplied_equity.parquet", columns=["cusip", "date", "mcap"])
eq["cusip"] = norm_cusip(eq["cusip"])
eq["m"] = pd.to_datetime(eq["date"]).dt.to_period("M")
eq = eq.drop_duplicates(["cusip", "m"])[["cusip", "m", "mcap"]]

df = link.merge(eq, on=["cusip", "m"], how="left")

# company equity: sum over distinct permnos within a permco (a bond's mcap is its issuer stock's cap)
pm = df.dropna(subset=["permco", "permno"])[["permco", "permno", "m", "mcap"]]
pm = pm.drop_duplicates(["permco", "permno", "m"])
pm = pm[pm["mcap"] > 0]
comp = pm.groupby(["permco", "m"], as_index=False)["mcap"].sum().rename(columns={"mcap": "ME_k"})
df = df.merge(comp, on=["permco", "m"], how="left")
df["ME"] = df["ME_k"] / 1000.0  # millions USD

# ---------------- fx ----------------
fx = pd.read_parquet(IN + "fx_monthly.parquet")
fx = fx[fx["tocurm"].isin(["USD", "CAD"])]
fxp = fx.pivot_table(index="datadate", columns="tocurm", values="exratm", aggfunc="first")
fxp["usd_per_cad"] = fxp["USD"] / fxp["CAD"]
fxp = fxp[["usd_per_cad"]].dropna()
fxp.index = pd.to_datetime(fxp.index).to_period("M")
fxp = fxp.sort_index()

# ---------------- annual accounts ----------------
cols = ["che", "dlc", "dltt", "invt", "mib", "pstk", "pstkl", "pstkrv"]

def prep(path, canad):
    use = ["GVKEY", "LINKPRIM", "LINKDT", "LINKENDDT", "datadate"] + cols + (["curncd"] if canad else [])
    a = pd.read_parquet(IN + path, columns=use)
    a["dd"] = pd.to_datetime(a["datadate"])
    ldt = pd.to_datetime(a["LINKDT"], errors="coerce")
    lend = a["LINKENDDT"].where(a["LINKENDDT"] != "E", "2262-01-01")
    lend = pd.to_datetime(lend, errors="coerce").fillna(pd.Timestamp("2262-01-01"))
    valid = ((ldt.isna() | (ldt <= a["dd"])) & (a["dd"] <= lend))
    a["_valid"] = (~valid).astype(int)
    a["_prim"] = a["LINKPRIM"].map({"P": 0, "C": 1, "J": 2, "N": 3}).fillna(4)
    a = a.sort_values(["GVKEY", "dd", "_valid", "_prim"])
    g = a.groupby(["GVKEY", "dd"], as_index=False)[cols].first()
    if canad:
        g["_ccy"] = "CAD"
        g["m"] = g["dd"].dt.to_period("M")
        g = g.merge(fxp, left_on="m", right_index=True, how="left")
        # fall back to latest earlier rate
        if g["usd_per_cad"].isna().any():
            idx = fxp.index
            vals = fxp["usd_per_cad"].values
            for i in g.index[g["usd_per_cad"].isna()]:
                pos = idx.searchsorted(g.at[i, "m"], side="right") - 1
                if pos >= 0:
                    g.at[i, "usd_per_cad"] = vals[pos]
        for c in cols:
            g[c] = g[c] * g["usd_per_cad"]
        g = g.drop(columns=["_ccy", "m", "usd_per_cad"])
    return g

ann = pd.concat([prep("ccm_annual.parquet", False), prep("ccm_annual_d1.parquet", True)], ignore_index=True)
ann = ann.drop_duplicates(["GVKEY", "dd"])

ann["pref"] = ann["pstkrv"].fillna(ann["pstkl"]).fillna(ann["pstk"]).fillna(0.0)
both_na = ann["dlc"].isna() & ann["dltt"].isna()
ann["debt"] = np.where(both_na, np.nan, ann["dlc"].fillna(0.0) + ann["dltt"].fillna(0.0))
ann["mibv"] = ann["mib"].fillna(0.0)
ann["invv"] = ann["invt"].fillna(0.0)
ann["net"] = ann["debt"] + ann["mibv"] + ann["pref"] - ann["che"] - ann["invv"]
ann["fm"] = ann["dd"].dt.to_period("M")
ann = ann[["GVKEY", "dd", "fm", "net"]]

# expand to usable months: fm+6 .. fm+17
parts = []
for k in range(6, 18):
    t = ann[["GVKEY", "dd", "net"]].copy()
    t["m"] = ann["fm"] + k
    parts.append(t)
ex = pd.concat(parts, ignore_index=True)
ex = ex.sort_values(["GVKEY", "m", "dd"]).drop_duplicates(["GVKEY", "m"], keep="last")
ex = ex.rename(columns={"GVKEY": "gvkey"})[["gvkey", "m", "net"]]

df["gvkey"] = df["gvkey"].astype("Int64")
ex["gvkey"] = ex["gvkey"].astype("Int64")
df = df.merge(ex, on=["gvkey", "m"], how="left")

val = (df["ME"] + df["net"]) / df["ME"]
val = val.where(df["ME"] > 0)
val = val.replace([np.inf, -np.inf], np.nan)

res = pd.DataFrame({
    "cusip": df["cusip"].astype(str),
    "date": df["m"].dt.to_timestamp(how="end").dt.normalize().astype("datetime64[ns]"),
    "value": val.astype("float64"),
})
res = res.drop_duplicates(["cusip", "date"])
import os
os.makedirs("/output", exist_ok=True)
res.to_parquet(OUT, index=False)
