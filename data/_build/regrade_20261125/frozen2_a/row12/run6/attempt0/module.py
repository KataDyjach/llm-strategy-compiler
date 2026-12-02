import pandas as pd, numpy as np

df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw"])
df["cusip"] = df["cusip"].astype(str).str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df["ret_vw"] = df["ret_vw"].astype("float64")
df["m"] = df["date"].dt.year * 12 + df["date"].dt.month - 1

# one row per bond-month
df = df.drop_duplicates(["cusip", "m"], keep="last").reset_index(drop=True)

base = df[["cusip", "m", "date"]].copy()
lg = np.log1p(df["ret_vw"].where(df["ret_vw"] > -1))
key = pd.DataFrame({"cusip": df["cusip"], "m": df["m"], "lg": lg})

total = np.zeros(len(base))
ok = np.ones(len(base), dtype=bool)
for k in range(1, 6):
    sh = key.copy()
    sh["m"] = sh["m"] + k  # return of month m is used at m+k
    sh = sh.rename(columns={"lg": "l"})
    mg = base[["cusip", "m"]].merge(sh, on=["cusip", "m"], how="left")
    v = mg["l"].to_numpy()
    ok &= ~np.isnan(v)
    total += np.nan_to_num(v)

value = np.where(ok, np.expm1(total), np.nan)
out = pd.DataFrame({"cusip": base["cusip"].astype(str), "date": base["date"].astype("datetime64[ns]"),
                    "value": value.astype("float64")})

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
