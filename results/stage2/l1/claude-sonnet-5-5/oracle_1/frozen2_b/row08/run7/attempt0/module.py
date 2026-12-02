import numpy as np
import pandas as pd
import os

IN = "/inputs/"


def mnum(s):
    return (s.dt.year * 12 + s.dt.month - 1).astype("int64")


# ---------------- quarterly records ----------------
qcols = ["GVKEY", "datadate", "fyearq", "fqtr", "rdq", "cogsq", "niq"]
main = pd.read_parquet(IN + "ccm_quarterly.parquet", columns=qcols)
d1 = pd.read_parquet(IN + "ccm_quarterly_d1.parquet", columns=qcols + ["curncdq"])
main["cur"] = "USD"
d1["cur"] = d1["curncdq"].fillna("CAD")
d1 = d1.drop(columns=["curncdq"])
d1g = set(d1["GVKEY"].unique())
main = main[~main["GVKEY"].isin(d1g)]
q = pd.concat([main, d1], ignore_index=True)
q = q.dropna(subset=["datadate", "fyearq", "fqtr"])
q["datadate"] = pd.to_datetime(q["datadate"])
q["rdq"] = pd.to_datetime(q["rdq"], errors="coerce")
q["prio"] = q["cogsq"].isna().astype(int)
q = q.sort_values("prio", kind="stable")
rec = q.groupby(["GVKEY", "datadate"], sort=False).first().reset_index()
rec["idx"] = 4 * rec["fyearq"].astype("int64") + rec["fqtr"].astype("int64")
rec["dmn"] = mnum(rec["datadate"])
ok = rec["rdq"].notna() & (rec["rdq"] >= rec["datadate"])
rec["m0"] = np.where(ok, mnum(rec["rdq"].fillna(rec["datadate"])), rec["dmn"] + 4)
rec["days"] = (rec["datadate"] - pd.Timestamp("1900-01-01")).dt.days.astype("int64")
rec["key"] = rec["idx"] * 100000 + rec["days"]

# positions
rec = rec.sort_values(["GVKEY", "idx", "datadate"]).reset_index(drop=True)
i = rec.groupby("GVKEY").cumcount()
rec["pos"] = i + (rec["idx"] - i).groupby(rec["GVKEY"]).cummax()

# four-quarter window
base = rec[["GVKEY", "pos", "niq", "m0"]]
S = rec[["GVKEY", "pos"]].copy()
S["sum"] = 0.0
S["ok"] = True
S["maxm0"] = -10**9
for k in range(4):
    r = base.copy()
    r["pos"] = r["pos"] + k
    r = r.rename(columns={"niq": "niq%d" % k, "m0": "m0%d" % k})
    S = S.merge(r, on=["GVKEY", "pos"], how="left")
    S["ok"] &= S["niq%d" % k].notna()
    S["sum"] += S["niq%d" % k].fillna(0)
    S["maxm0"] = np.maximum(S["maxm0"], S["m0%d" % k].fillna(10**9))
S.loc[~S["ok"], "sum"] = np.nan
S.loc[~S["ok"], "maxm0"] = 10**9
rec = rec.merge(S[["GVKEY", "pos", "sum", "maxm0"]], on=["GVKEY", "pos"], how="left")
rec = rec.reset_index(drop=True)
rec["rid"] = np.arange(len(rec))

# FX
fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
fx = fx.dropna(subset=["exratm", "datadate"])
fx["mn"] = mnum(pd.to_datetime(fx["datadate"]))
fx = fx.groupby(["mn", "tocurm"], sort=False)["exratm"].first().reset_index()
usd = fx[fx["tocurm"] == "USD"].set_index("mn")["exratm"]
fxc = fx.copy()
fxc["usd"] = fxc["mn"].map(usd)
fxc["fx"] = fxc["usd"] / fxc["exratm"]
fxc = fxc.rename(columns={"tocurm": "cur", "mn": "dmn"})[["dmn", "cur", "fx"]]
rec = rec.merge(fxc, on=["dmn", "cur"], how="left")
rec.loc[rec["cur"] == "USD", "fx"] = 1.0
rec = rec.sort_values("rid").reset_index(drop=True)
rec["val_ni"] = rec["sum"] * rec["fx"]

# running newest-by-index record per gvkey
st = rec[["GVKEY", "m0", "key", "rid"]].sort_values(["GVKEY", "m0", "key"]).reset_index(drop=True)
cm = st.groupby("GVKEY")["key"].cummax()
st["best"] = np.where(st["key"] == cm, st["rid"], np.nan)
st["best"] = st.groupby("GVKEY")["best"].ffill()
states = st.groupby(["GVKEY", "m0"], sort=False).last().reset_index()[["GVKEY", "m0", "best"]]
states = states.rename(columns={"m0": "mn"})
states["best"] = states["best"].astype("int64")
states = states.sort_values("mn")

# ---------------- bond-months ----------------
lk = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
lk["cusip"] = lk["cusip"].astype(str).str.strip().str.upper()
lk["date"] = pd.to_datetime(lk["date"])
lk["mn"] = mnum(lk["date"])
lk["outdate"] = (lk["date"] + pd.offsets.MonthEnd(0)).astype("datetime64[ns]")
eq = pd.read_parquet(IN + "supplied_equity.parquet", columns=["cusip", "date", "mcap"])
eq["cusip"] = eq["cusip"].astype(str).str.strip().str.upper()
eq["mn"] = mnum(pd.to_datetime(eq["date"]))
eq = eq.drop_duplicates(["cusip", "mn"])[["cusip", "mn", "mcap"]]
lk = lk.merge(eq, on=["cusip", "mn"], how="left")
lk["value"] = np.nan

has = lk["gvkey"].notna()
sub = lk.loc[has, ["mn", "gvkey"]].copy()
sub["GVKEY"] = sub["gvkey"].astype("int64")
sub["orig"] = sub.index
sub = sub.sort_values("mn")
m = pd.merge_asof(sub, states, on="mn", by="GVKEY", direction="backward")
m = m.dropna(subset=["best"])
b = m["best"].astype("int64").values
m["m0b"] = rec["m0"].values[b]
m["ni"] = rec["val_ni"].values[b]
m["maxm0"] = rec["maxm0"].values[b]
valid = (m["mn"] <= m["m0b"] + 5) & (m["mn"] >= m["maxm0"]) & m["ni"].notna()
m = m[valid]
mc = lk.loc[m["orig"].values, "mcap"].values
v = m["ni"].values / (mc / 1000.0)
v = np.where((mc == 0) | np.isnan(mc), np.nan, v)
v = np.where(np.isfinite(v), v, np.nan)
lk.loc[m["orig"].values, "value"] = v

out = pd.DataFrame({"cusip": lk["cusip"].astype(str), "date": lk["outdate"],
                    "value": lk["value"].astype("float64")})
out = out.drop_duplicates(["cusip", "date"])
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
