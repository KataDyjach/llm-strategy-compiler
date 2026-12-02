import numpy as np
import pandas as pd

panel = pd.read_parquet(
    "/inputs/panel.parquet", columns=["cusip", "date", "fce_val", "ff17num"]
)
panel["cusip"] = panel["cusip"].astype(object).astype(str).str.strip().str.upper()
panel["date"] = pd.to_datetime(panel["date"]).astype("datetime64[ns]")
panel["date"] = panel["date"] + pd.offsets.MonthEnd(0)
panel["fce"] = panel["fce_val"].astype("float64")  # Int64 -> float with NaN
panel["ind"] = panel["ff17num"].astype("float64")
panel = panel[["cusip", "date", "fce", "ind"]]
panel = panel.drop_duplicates(["cusip", "date"], keep="last")

mom = pd.read_parquet("/inputs/supplied_mom6.parquet", columns=["cusip", "date", "mom6_m"])
mom["cusip"] = mom["cusip"].astype(object).astype(str).str.strip().str.upper()
mom["date"] = pd.to_datetime(mom["date"]).astype("datetime64[ns]")
mom["date"] = mom["date"] + pd.offsets.MonthEnd(0)
mom["mom"] = mom["mom6_m"].astype("float64")
mom = mom[["cusip", "date", "mom"]].drop_duplicates(["cusip", "date"], keep="last")

df = panel.merge(mom, on=["cusip", "date"], how="left")
ok = df["mom"].notna() & df["ind"].notna() & df["fce"].notna()
df["w"] = np.where(ok, np.maximum(df["fce"].fillna(0.0), 0.0) + 1e-12, np.nan)
df["wm"] = df["w"] * df["mom"]
df["ind_key"] = df["ind"]

e = df[ok]
g = e.groupby(["date", "ind_key"], sort=False)
agg = pd.DataFrame({"sw": g["w"].sum(), "swm": g["wm"].sum()}).reset_index()
agg["ind_mean"] = agg["swm"] / agg["sw"]

df = df.merge(agg[["date", "ind_key", "ind_mean"]], on=["date", "ind_key"], how="left")
df["value"] = np.where(ok, df["mom"] - df["ind_mean"], np.nan).astype("float64")

out = df[["cusip", "date", "value"]].copy()
out["cusip"] = out["cusip"].astype(str)
out["date"] = out["date"].astype("datetime64[ns]")
out["value"] = out["value"].astype("float64")

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
