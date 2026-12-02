import numpy as np
import pandas as pd
import os

IN = "/inputs/"
os.makedirs("/output", exist_ok=True)

# ---------- link ----------
link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
d = pd.to_datetime(link["date"]).dt.to_period("M")
link["mi"] = (d.dt.year * 12 + d.dt.month - 1).astype("int64")
link["date"] = d.dt.to_timestamp("M").astype("datetime64[ns]")
link["gvkey"] = link["gvkey"].astype("Int64")

# ---------- fx ----------
fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
fd = pd.to_datetime(fx["datadate"])
fx["ym"] = (fd.dt.year * 12 + fd.dt.month - 1).astype("int64")
fx = fx[fx["tocurm"].isin(["USD", "CAD"])]
fxp = fx.groupby(["ym", "tocurm"])["exratm"].mean().unstack()
cad_usd = (fxp["USD"] / fxp["CAD"]).rename("cad_usd")  # USD per 1 CAD

# ---------- annual ----------
cols = ["GVKEY", "LINKPRIM", "datadate", "dlc", "dltt"]
a1 = pd.read_parquet(IN + "ccm_annual.parquet", columns=cols)
a1["cur"] = "USD"
a2 = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=cols + ["curncd"])
a2["cur"] = a2["curncd"].fillna("CAD")
a2 = a2.drop(columns="curncd")
A = pd.concat([a1, a2], ignore_index=True)
dd = pd.to_datetime(A["datadate"])
A["d"] = (dd.dt.year * 12 + dd.dt.month - 1).astype("int64")
A["nn"] = A["dlc"].notna().astype(int) + A["dltt"].notna().astype(int)
A["pr"] = A["LINKPRIM"].map({"P": 0, "C": 1, "J": 2, "N": 3}).fillna(4)
A = A.sort_values(["GVKEY", "d", "nn", "pr"], ascending=[True, True, False, True])
A = A.drop_duplicates(["GVKEY", "d"], keep="first")
A["debt"] = A[["dlc", "dltt"]].sum(axis=1, min_count=1)
A = A.merge(cad_usd, left_on="d", right_index=True, how="left")
A["debt"] = np.where(A["cur"] == "CAD", A["debt"] * A["cad_usd"], A["debt"])
A["usable"] = A["d"] + 6
A = A[["GVKEY", "d", "usable", "debt"]].rename(columns={"GVKEY": "gvkey"})
A["gvkey"] = A["gvkey"].astype("int64")

# ---------- match ----------
L = link[link["gvkey"].notna()].copy()
L["gvkey"] = L["gvkey"].astype("int64")
u = L[["gvkey", "mi"]].drop_duplicates().sort_values("mi")
A = A.sort_values("usable")
m = pd.merge_asof(u, A, left_on="mi", right_on="usable", by="gvkey", direction="backward")
m.loc[m["mi"] > m["usable"] + 11, "debt"] = np.nan
m = m[["gvkey", "mi", "debt"]]

out = link.merge(m, on=["gvkey", "mi"], how="left") if False else None
link["gvkey_i"] = link["gvkey"].astype("float64")
m["gvkey_i"] = m["gvkey"].astype("float64")
out = link.merge(m[["gvkey_i", "mi", "debt"]], on=["gvkey_i", "mi"], how="left")
res = pd.DataFrame({"cusip": out["cusip"].astype(str),
                    "date": out["date"].astype("datetime64[ns]"),
                    "value": out["debt"].astype("float64")})
res = res.drop_duplicates(["cusip", "date"], keep="first")
res.to_parquet("/output/result.parquet", index=False)
