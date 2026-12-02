import numpy as np
import pandas as pd

def main():
    df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw"])
    df["cusip"] = df["cusip"].astype(object)
    df = df[df["cusip"].notna()].copy()
    df["cusip"] = df["cusip"].astype(str)
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
    df["ret_vw"] = df["ret_vw"].astype("float64")
    df.loc[~np.isfinite(df["ret_vw"]), "ret_vw"] = np.nan

    df["key"] = df["cusip"].str.strip().str.upper()
    df["per"] = df["date"].dt.to_period("M")
    df = df.drop_duplicates(["key", "per"], keep="last")

    p0, p1 = df["per"].min(), df["per"].max()
    grid = pd.period_range(p0, p1, freq="M")
    wide = df.pivot(index="per", columns="key", values="ret_vw").reindex(grid)

    sk = wide.rolling(window=60, min_periods=12).skew()

    sk_long = sk.stack(dropna=False)
    sk_long.index.names = ["per", "key"]
    sk_long = sk_long.rename("value").reset_index()

    out = df[["cusip", "key", "per", "date"]].merge(sk_long, on=["key", "per"], how="left")
    out["value"] = out["value"].astype("float64")
    out.loc[~np.isfinite(out["value"]), "value"] = np.nan
    out = out[["cusip", "date", "value"]]
    out["date"] = out["date"].astype("datetime64[ns]")

    import os
    os.makedirs("/output", exist_ok=True)
    out.to_parquet("/output/result.parquet", index=False)

main()
