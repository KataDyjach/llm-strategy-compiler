import pandas as pd
import numpy as np
import os

def norm(s):
    return s.astype(str).str.strip().str.upper()

# Base universe: the panel's bond-months (calendar month ends)
p = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date"])
p["cusip"] = p["cusip"].astype(object)
p = p[p["cusip"].notna()].copy()
p["cusip"] = p["cusip"].astype(str)
p["key"] = norm(p["cusip"])
p["date"] = pd.to_datetime(p["date"]).astype("datetime64[ns]")
p["ym"] = p["date"].dt.to_period("M")
p = p.drop_duplicates(["key", "ym"])

m = pd.read_parquet("/inputs/supplied_mom6.parquet", columns=["cusip", "date", "mom6_m"])
m["key"] = norm(m["cusip"])
m["ym"] = pd.to_datetime(m["date"]).dt.to_period("M")  # first-of-month row -> that calendar month
m["mom6_m"] = m["mom6_m"].astype("float64")
m = m[["key", "ym", "mom6_m"]].drop_duplicates(["key", "ym"])

r = pd.read_parquet("/inputs/supplied_rating.parquet", columns=["cusip", "date", "rating"])
r["key"] = norm(r["cusip"])
r["ym"] = pd.to_datetime(r["date"]).dt.to_period("M")
r = r[["key", "ym", "rating"]].drop_duplicates(["key", "ym"])

df = p.merge(m, on=["key", "ym"], how="left").merge(r, on=["key", "ym"], how="left")
df["value"] = (df["mom6_m"] * df["rating"]).astype("float64")
df.loc[~np.isfinite(df["value"]), "value"] = np.nan

out = df[["cusip", "date", "value"]].copy()
out["cusip"] = out["cusip"].astype(str)
out["date"] = out["date"].astype("datetime64[ns]")
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
