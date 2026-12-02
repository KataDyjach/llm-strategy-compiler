import numpy as np
import pandas as pd

def main():
    df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw"])
    df["cusip"] = df["cusip"].astype(str).str.strip().str.upper()
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
    df["ret_vw"] = df["ret_vw"].astype("float64")
    df.loc[~np.isfinite(df["ret_vw"]), "ret_vw"] = np.nan

    # month index (calendar months)
    df["m"] = df["date"].dt.year * 12 + df["date"].dt.month
    df = df.drop_duplicates(["cusip", "m"], keep="last").reset_index(drop=True)

    codes, uniq = pd.factorize(df["cusip"])
    df["c"] = codes
    mmin, mmax = int(df["m"].min()), int(df["m"].max())
    nm = mmax - mmin + 1
    nc = len(uniq)

    mat = np.full((nm, nc), np.nan)
    mat[df["m"].values - mmin, df["c"].values] = df["ret_vw"].values

    wide = pd.DataFrame(mat)
    sd = wide.rolling(24, min_periods=12).std(ddof=1).values

    df["value"] = sd[df["m"].values - mmin, df["c"].values]
    out = df[["cusip", "date", "value"]].copy()
    out["value"] = out["value"].astype("float64")
    import os
    os.makedirs("/output", exist_ok=True)
    out.to_parquet("/output/result.parquet", index=False)

main()
