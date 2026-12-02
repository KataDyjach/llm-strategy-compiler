import pandas as pd
import numpy as np
import os

panel = pd.read_parquet("/inputs/panel.parquet",
                        columns=["cusip", "date", "fce_val", "ff17num"])
panel["cusip"] = panel["cusip"].astype(object).astype(str).str.strip().str.upper()
panel["date"] = pd.to_datetime(panel["date"]).dt.to_period("M").dt.to_timestamp("M").astype("datetime64[ns]")
panel["fce"] = panel["fce_val"].astype("float64")
panel = panel.drop(columns=["fce_val"])
panel = panel.drop_duplicates(["cusip", "date"], keep="last")

mom = pd.read_parquet("/inputs/supplied_mom6.parquet")
mom["cusip"] = mom["cusip"].astype(object).astype(str).str.strip().str.upper()
mom["date"] = pd.to_datetime(mom["date"]).dt.to_period("M").dt.to_timestamp("M").astype("datetime64[ns]")
mom["mom6_m"] = mom["mom6_m"].astype("float64")
mom = mom.drop_duplicates(["cusip", "date"], keep="last")

df = mom.merge(panel, on=["cusip", "date"], how="left")
elig = df["mom6_m"].notna() & df["ff17num"].notna() & df["fce"].notna()
df["w"] = np.where(elig, np.maximum(df["fce"].fillna(0.0), 0.0) + 1e-12, 0.0)
df["wm"] = np.where(elig, df["w"] * df["mom6_m"].fillna(0.0), 0.0)
df["ind"] = df["ff17num"].fillna(-1)
g = df.groupby(["date", "ind"])
sw = g["w"].transform("sum")
swm = g["wm"].transform("sum")
mean = swm / sw.where(sw > 0)
val = df["mom6_m"] - mean
val = val.where(elig)

out = pd.DataFrame({"cusip": df["cusip"].astype(str),
                    "date": df["date"].astype("datetime64[ns]"),
                    "value": val.astype("float64")})
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
