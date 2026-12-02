import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

W = 60
MINOBS = 12


def main():
    df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw"])
    df["cusip"] = df["cusip"].astype(object).astype(str).str.strip().str.upper()
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
    df["ret_vw"] = df["ret_vw"].astype("float64")
    df = df[np.isfinite(df["ret_vw"].to_numpy())]
    # calendar month index
    df["m"] = df["date"].dt.year * 12 + df["date"].dt.month
    df = df.drop_duplicates(["cusip", "m"], keep="last")
    df = df.sort_values(["cusip", "m"]).reset_index(drop=True)

    codes, uniq = pd.factorize(df["cusip"])
    m0 = int(df["m"].min())
    M = int(df["m"].max()) - m0 + 1
    mi = (df["m"].to_numpy() - m0).astype(np.int64)
    ret = df["ret_vw"].to_numpy()
    nb = len(uniq)

    # month-end dates by index
    month_ends = (pd.PeriodIndex(
        [pd.Period(year=(m0 + i - 1) // 12, month=(m0 + i - 1) % 12 + 1, freq="M")
         for i in range(M)]).to_timestamp(how="end").normalize())
    month_ends = np.asarray(month_ends.values, dtype="datetime64[ns]")

    out_c, out_d, out_v = [], [], []
    chunk = 1500
    for s in range(0, nb, chunk):
        e = min(nb, s + chunk)
        sel = (codes >= s) & (codes < e)
        r = codes[sel] - s
        X = np.full((e - s, M + W - 1), np.nan)
        X[r, mi[sel] + W - 1] = ret[sel]
        win = sliding_window_view(X, W, axis=1)  # (B, M, W)
        n = np.sum(~np.isnan(win), axis=2).astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = np.nanmean(win, axis=2)
            c = win - mean[:, :, None]
            m2 = np.nansum(c ** 2, axis=2) / n
            m3 = np.nansum(c ** 3, axis=2) / n
            ms = np.nanmean(win ** 2, axis=2)
            sk = m3 / m2 ** 1.5
        bad = (n < MINOBS) | ~(m2 > 1e-14 * ms) | ~np.isfinite(sk)
        cur = ~np.isnan(X[:, W - 1:])
        sk = np.where(bad, np.nan, sk)
        bi, ti = np.nonzero(cur)
        out_c.append(uniq[bi + s].to_numpy() if hasattr(uniq, "to_numpy") else np.asarray(uniq)[bi + s])
        out_d.append(month_ends[ti])
        out_v.append(sk[bi, ti])

    res = pd.DataFrame({
        "cusip": np.concatenate(out_c).astype(str),
        "date": np.concatenate(out_d).astype("datetime64[ns]"),
        "value": np.concatenate(out_v).astype("float64"),
    })
    import os
    os.makedirs("/output", exist_ok=True)
    res.to_parquet("/output/result.parquet", index=False)


main()
