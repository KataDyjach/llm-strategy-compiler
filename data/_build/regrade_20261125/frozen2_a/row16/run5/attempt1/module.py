import numpy as np
import pandas as pd
import os

IN = "/inputs/"
os.makedirs("/output", exist_ok=True)

# ---------- bond panel: link + equity ----------
link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey", "permno", "permco"])
eq = pd.read_parquet(IN + "supplied_equity.parquet", columns=["cusip", "date", "mcap"])

for d in (link, eq):
    d["cusip"] = d["cusip"].astype(str).str.strip().str.upper()
    d["date"] = pd.to_datetime(d["date"]).astype("datetime64[ns]")
    d["m"] = (d["date"].dt.year.astype("int64") * 12 + d["date"].dt.month.astype("int64") - 1).astype("int64")
link = link.drop_duplicates(["cusip", "m"])
eq = eq.drop_duplicates(["cusip", "m"])

panel = link.merge(eq[["cusip", "m", "mcap"]], on=["cusip", "m"], how="left")
panel["date"] = (panel["date"].dt.to_period("M").dt.to_timestamp("M")).astype("datetime64[ns]")
panel["gvkey"] = panel["gvkey"].astype("Int64")
panel["permco"] = panel["permco"].astype("Int64")
panel["permno"] = panel["permno"].astype("Int64")

# company equity value: sum over distinct permnos of a permco in the month (thousand USD -> million)
pp = panel.loc[panel["permco"].notna() & panel["permno"].notna() & panel["mcap"].notna(),
               ["permco", "permno", "m", "mcap"]]
pp = pp.drop_duplicates(["permco", "permno", "m"])
comp = pp.groupby(["permco", "m"], as_index=False)["mcap"].sum().rename(columns={"mcap": "cme"})
panel = panel.merge(comp, on=["permco", "m"], how="left")
panel["me"] = panel["cme"].where(panel["cme"].notna(), panel["mcap"]) / 1000.0
panel.loc[~(panel["me"] > 0), "me"] = np.nan

# ---------- annual accounts ----------
cols = ["dlc", "dltt", "mib", "pstk", "pstkl", "pstkrv", "che", "invt"]
prio = {"P": 0, "C": 1, "J": 2, "N": 3}

def prep(df, cur):
    df = df.copy()
    df["pr"] = df["LINKPRIM"].map(prio).fillna(9)
    df = df.sort_values(["GVKEY", "datadate", "pr"])
    g = df.groupby(["GVKEY", "datadate"], as_index=False)[cols].first()  # first non-null by priority
    g["cur"] = cur if cur is not None else "USD"
    return g

a1 = prep(pd.read_parquet(IN + "ccm_annual.parquet",
                          columns=["GVKEY", "LINKPRIM", "datadate"] + cols), None)
a2 = prep(pd.read_parquet(IN + "ccm_annual_d1.parquet",
                          columns=["GVKEY", "LINKPRIM", "datadate"] + cols), "CAD")
a1["src"] = 0
a2["src"] = 1
ann = pd.concat([a1, a2], ignore_index=True).sort_values(["GVKEY", "datadate", "src"])
ann = ann.drop_duplicates(["GVKEY", "datadate"], keep="first")

# fx: USD per CAD at datadate
fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
fx = fx[fx["tocurm"].isin(["USD", "CAD"])]
fxw = fx.pivot_table(index="datadate", columns="tocurm", values="exratm", aggfunc="first")
fxw["usd_per_cad"] = fxw["USD"] / fxw["CAD"]
fxw = fxw[["usd_per_cad"]].dropna().reset_index()
fxw["fd"] = pd.to_datetime(fxw["datadate"]).astype("datetime64[ns]")
fxw = fxw.sort_values("fd")

ann["dd"] = pd.to_datetime(ann["datadate"]).astype("datetime64[ns]")
ann = ann.sort_values("dd")
ann = pd.merge_asof(ann, fxw[["fd", "usd_per_cad"]], left_on="dd", right_on="fd", direction="backward",
                    tolerance=pd.Timedelta(days=45))
rate = np.where(ann["cur"] == "CAD", ann["usd_per_cad"], 1.0)

pref = ann["pstkrv"].where(ann["pstkrv"].notna(), ann["pstkl"].where(ann["pstkl"].notna(), ann["pstk"]))
debt_missing = ann["dlc"].isna() & ann["dltt"].isna()
num = (ann["dlc"].fillna(0) + ann["dltt"].fillna(0) + ann["mib"].fillna(0) + pref.fillna(0)
       - ann["che"] - ann["invt"].fillna(0))
num = num.where(~debt_missing & ann["che"].notna())
ann["net"] = num * rate  # million USD

ann["start"] = (ann["dd"].dt.year.astype("int64") * 12 + ann["dd"].dt.month.astype("int64") - 1 + 6).astype("int64")
ann_k = ann[["GVKEY", "start", "net"]].rename(columns={"GVKEY": "gv"})
ann_k["gv"] = ann_k["gv"].astype("int64")
ann_k = ann_k.drop_duplicates(["gv", "start"], keep="last").sort_values("start").reset_index(drop=True)

# ---------- as-of join ----------
pn = panel[panel["gvkey"].notna()].copy()
pn["gv"] = pn["gvkey"].astype("int64")
pn["m"] = pn["m"].astype("int64")
pn = pn.sort_values("m").reset_index(drop=True)
mm = pd.merge_asof(pn, ann_k, left_on="m", right_on="start", by="gv", direction="backward")
ok = (mm["m"] - mm["start"]) <= 11
mm["net"] = mm["net"].where(ok)
mm["value"] = (mm["me"] + mm["net"]) / mm["me"]
mm["value"] = mm["value"].replace([np.inf, -np.inf], np.nan)

res = panel[["cusip", "date"]].merge(mm[["cusip", "date", "value"]], on=["cusip", "date"], how="left")
res = res.drop_duplicates(["cusip", "date"])
res["value"] = res["value"].astype("float64")
res["date"] = res["date"].astype("datetime64[ns]")
res[["cusip", "date", "value"]].to_parquet("/output/result.parquet", index=False)
