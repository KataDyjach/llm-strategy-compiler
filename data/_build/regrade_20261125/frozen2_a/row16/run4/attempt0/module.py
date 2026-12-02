import numpy as np
import pandas as pd
import os

IN = "/inputs/"
os.makedirs("/output", exist_ok=True)

def midx(s):
    d = pd.to_datetime(s)
    return (d.dt.year * 12 + d.dt.month - 1).astype("int64")

# ---------- equity & link ----------
eq = pd.read_parquet(IN + "supplied_equity.parquet", columns=["cusip", "date", "mcap"])
lk = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey", "permco"])
for d in (eq, lk):
    d["cusip"] = d["cusip"].astype(str).str.strip().str.upper()
    d["m"] = midx(d["date"])
eq["date"] = pd.to_datetime(eq["date"]).dt.to_period("M").dt.to_timestamp("M")
eq = eq.drop_duplicates(["cusip", "m"])
lk = lk.drop_duplicates(["cusip", "m"])[["cusip", "m", "gvkey", "permco"]]
df = eq.merge(lk, on=["cusip", "m"], how="left")
df["mcap"] = df["mcap"].where(df["mcap"] > 0)
# company-level equity value: one value per permco-month (avoids share-class double count)
pc = df.dropna(subset=["permco"]).groupby(["permco", "m"])["mcap"].max().rename("mcap_co").reset_index()
df = df.merge(pc, on=["permco", "m"], how="left")
df["me"] = df["mcap_co"].fillna(df["mcap"]) / 1000.0  # millions USD

# ---------- annual accounts ----------
cols = ["GVKEY", "LINKPRIM", "datadate", "che", "dlc", "dltt", "invt", "mib", "pstk", "pstkl", "pstkrv"]
a1 = pd.read_parquet(IN + "ccm_annual.parquet", columns=cols)
a1["cur"] = "USD"
a2 = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=cols + ["curncd"])
a2["cur"] = a2["curncd"].fillna("CAD")
a2 = a2.drop(columns="curncd")
a1["src"] = 0
a2["src"] = 1
a = pd.concat([a1, a2], ignore_index=True)
a["pr"] = a["LINKPRIM"].map({"P": 0, "C": 1, "J": 2, "N": 3}).fillna(4)
a = a.sort_values(["GVKEY", "datadate", "src", "pr"], kind="mergesort")
val = ["che", "dlc", "dltt", "invt", "mib", "pstk", "pstkl", "pstkrv"]
g = a.groupby(["GVKEY", "datadate"], sort=False)
acc = g[val].first()
acc["cur"] = g["cur"].first()
acc = acc.reset_index()

# FX conversion to USD
fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
fx["m"] = midx(fx["datadate"])
fx = fx.drop_duplicates(["tocurm", "m"])
usd = fx[fx.tocurm == "USD"].set_index("m")["exratm"]
cad = fx[fx.tocurm == "CAD"].set_index("m")["exratm"]
rate = (usd / cad).dropna().sort_index()  # USD per CAD
acc["p"] = midx(acc["datadate"])
r = rate.reindex(range(int(rate.index.min()), int(max(rate.index.max(), acc["p"].max())) + 1)).ffill()
acc["fxr"] = np.where(acc["cur"] == "USD", 1.0, acc["p"].map(r))
acc.loc[(acc["cur"] != "USD") & (acc["cur"] != "CAD"), "fxr"] = np.nan

pref = acc["pstkrv"].fillna(acc["pstkl"]).fillna(acc["pstk"]).fillna(0.0)
debt = acc["dlc"].fillna(0.0) + acc["dltt"].fillna(0.0)
debt = debt.where(acc["dlc"].notna() | acc["dltt"].notna())
net = debt + acc["mib"].fillna(0.0) + pref - acc["che"] - acc["invt"].fillna(0.0)
acc["net"] = net * acc["fxr"]
acc = acc[["GVKEY", "p", "net"]].rename(columns={"GVKEY": "gvkey"})
acc["start"] = acc["p"] + 6
acc = acc.sort_values(["start", "gvkey"]).drop_duplicates(["gvkey", "start"], keep="last")

# ---------- match ----------
has = df["gvkey"].notna()
left = df[has].copy()
left["gvkey"] = left["gvkey"].astype("int64")
left = left.sort_values("m")
res = pd.merge_asof(left, acc.sort_values("start"), left_on="m", right_on="start",
                    by="gvkey", direction="backward")
ok = res["m"] <= res["p"] + 17
res["net"] = res["net"].where(ok)
res["value"] = (res["me"] + res["net"]) / res["me"]
res["value"] = res["value"].replace([np.inf, -np.inf], np.nan)

out = df[["cusip", "date", "m"]].merge(res[["cusip", "m", "value"]], on=["cusip", "m"], how="left")
out = out[["cusip", "date", "value"]]
out["value"] = out["value"].astype("float64")
out["date"] = pd.to_datetime(out["date"]).astype("datetime64[ns]")
out.to_parquet("/output/result.parquet", index=False)
