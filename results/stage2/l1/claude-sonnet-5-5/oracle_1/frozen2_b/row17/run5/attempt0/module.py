import numpy as np
import pandas as pd

IN = "/inputs/"
cols = ["GVKEY", "datadate", "fyearq", "fqtr", "rdq", "atq", "saleq", "cogsq"]


def load(fn):
    d = pd.read_parquet(IN + fn, columns=cols)
    return d


main = load("ccm_quarterly.parquet")
d1 = load("ccm_quarterly_d1.parquet")
d1_keys = set(d1["GVKEY"].unique())
main = main[~main["GVKEY"].isin(d1_keys)]
q = pd.concat([main, d1], ignore_index=True)
q["fo"] = np.arange(len(q))
q = q.dropna(subset=["datadate", "fyearq", "fqtr"])
q["prio"] = np.where(q["cogsq"].notna(), 0, 1)
q = q.sort_values(["prio", "fo"], kind="stable")
c = q.groupby(["GVKEY", "datadate"], sort=False).first().reset_index()
c["dd"] = pd.to_datetime(c["datadate"], errors="coerce")
c = c.dropna(subset=["dd"])
c["rd"] = pd.to_datetime(c["rdq"], errors="coerce")
c["idx"] = 4 * c["fyearq"].astype(int) + c["fqtr"].astype(int)
ddm = c["dd"].dt.year * 12 + c["dd"].dt.month - 1  # month ordinal of quarter end
ok = c["rd"].notna() & (c["rd"] >= c["dd"])
rdm = c["rd"].dt.year * 12 + c["rd"].dt.month - 1
c["um"] = np.where(ok, rdm, ddm + 4)
c["ratio"] = np.where(c["atq"] != 0, c["saleq"] / c["atq"], np.nan)
c.loc[~np.isfinite(c["ratio"]), "ratio"] = np.nan
c = c.sort_values(["GVKEY", "idx", "dd"]).reset_index(drop=True)

# per-gvkey computation
recs = []
for g, df in c.groupby("GVKEY", sort=False):
    idx = df["idx"].values
    pos = np.empty(len(idx), dtype=np.int64)
    prev = None
    for i, v in enumerate(idx):
        p = v if prev is None else max(v, prev + 1)
        pos[i] = p
        prev = p
    p0 = pos[0]
    n = pos[-1] - p0 + 1
    arr = np.full(n, np.nan)
    arr[pos - p0] = df["ratio"].values
    s = pd.Series(arr).rolling(80, min_periods=10).std(ddof=1)
    avg = (s.shift(1) + s.shift(2) + s.shift(3) + s.shift(4)) / 4.0
    val = avg.values[pos - p0]
    recs.append(pd.DataFrame({"gvkey": g, "um": df["um"].values,
                              "val": val}).assign(rank=np.arange(len(df))))
R = pd.concat(recs, ignore_index=True)
Rg = {g: d for g, d in R.groupby("gvkey", sort=False)}

link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["date"] = pd.to_datetime(link["date"]).dt.to_period("M").dt.to_timestamp("M")
link["mo"] = link["date"].dt.year * 12 + link["date"].dt.month - 1
lk = link.dropna(subset=["gvkey"]).copy()
lk["gvkey"] = lk["gvkey"].astype("int64")
pairs = lk[["gvkey", "mo"]].drop_duplicates()

out = []
for g, d in pairs.groupby("gvkey", sort=False):
    mo = d["mo"].values
    if g not in Rg:
        continue
    r = Rg[g]
    um = r["um"].values
    vals = r["val"].values
    mask = um[None, :] <= mo[:, None]
    rk = np.where(mask, np.arange(len(um))[None, :], -1)
    best = rk.max(axis=1)
    has = best >= 0
    bi = np.where(has, best, 0)
    age = mo - um[bi]
    v = np.where(has & (age >= 0) & (age <= 5), vals[bi], np.nan)
    out.append(pd.DataFrame({"gvkey": g, "mo": mo, "value": v}))
res = pd.concat(out, ignore_index=True) if out else pd.DataFrame(
    {"gvkey": [], "mo": [], "value": []})

link = link.merge(res, left_on=[link["gvkey"].astype("Int64"), "mo"],
                  right_on=[res["gvkey"].astype("Int64"), "mo"],
                  how="left", suffixes=("", "_r")) if False else link
lk2 = lk.merge(res, on=["gvkey", "mo"], how="left")
final = lk2[["cusip", "date", "value"]]
nolink = link[link["gvkey"].isna()][["cusip", "date"]].assign(value=np.nan)
final = pd.concat([final, nolink], ignore_index=True)
final["value"] = final["value"].astype("float64")
final = final.drop_duplicates(["cusip", "date"])
final["date"] = final["date"].astype("datetime64[ns]")
import os
os.makedirs("/output", exist_ok=True)
final.to_parquet("/output/result.parquet", index=False)
