import numpy as np
import pandas as pd

df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw", "tret"])
df["cusip"] = df["cusip"].astype(str).str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df["cr"] = df["ret_vw"].astype("float64") - df["tret"].astype("float64")
df = df[["cusip", "date", "cr"]]
# month index (calendar months)
df["m"] = df["date"].dt.year * 12 + df["date"].dt.month - 1
df = df.drop_duplicates(["cusip", "m"], keep="last")

codes, uniq = pd.factorize(df["cusip"])
m0 = int(df["m"].min())
m1 = int(df["m"].max())
T = m1 - m0 + 1
N = len(uniq)
grid = np.full((N, T), np.nan)
ok = df["cr"].notna().values
grid[codes[ok], (df["m"].values[ok] - m0)] = df["cr"].values[ok]

W, MINOBS = 36, 12
out_c, out_d, out_v = [], [], []
for t in range(T):
    cur = grid[:, t]
    rows = np.where(~np.isnan(cur))[0]
    if rows.size == 0:
        continue
    lo = max(0, t - W + 1)
    win = grid[rows, lo:t + 1]
    cnt = (~np.isnan(win)).sum(axis=1)
    srt = np.sort(win, axis=1)  # NaN sorted to the end
    if srt.shape[1] >= 2:
        val = srt[:, 1].copy()
    else:
        val = np.full(rows.size, np.nan)
    val[cnt < MINOBS] = np.nan
    mm = m0 + t
    date = pd.Timestamp(year=mm // 12, month=mm % 12 + 1, day=1) + pd.offsets.MonthEnd(0)
    out_c.append(uniq[rows])
    out_d.append(np.full(rows.size, np.datetime64(date, "ns")))
    out_v.append(val)

res = pd.DataFrame({
    "cusip": np.concatenate(out_c).astype(str),
    "date": np.concatenate(out_d).astype("datetime64[ns]"),
    "value": np.concatenate(out_v).astype("float64"),
})
import os
os.makedirs("/output", exist_ok=True)
res.to_parquet("/output/result.parquet", index=False)
