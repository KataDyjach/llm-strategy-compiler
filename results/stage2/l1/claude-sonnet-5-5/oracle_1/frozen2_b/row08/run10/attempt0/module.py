import numpy as np
import pandas as pd

IN = "/inputs/"


def month_idx(s):
    return (s.dt.year * 12 + s.dt.month - 1).astype("int64")


def load_q(path, has_cur):
    cols = ["GVKEY", "datadate", "fyearq", "fqtr", "rdq", "cogsq", "niq"]
    if has_cur:
        cols.append("curncdq")
    d = pd.read_parquet(IN + path, columns=cols)
    d["order"] = np.arange(len(d))
    d["datadate"] = pd.to_datetime(d["datadate"], errors="coerce")
    d = d[d["datadate"].notna() & d["fyearq"].notna() & d["fqtr"].notna()]
    d["prio"] = (~d["cogsq"].notna()).astype(int)
    d = d.sort_values(["prio", "order"], kind="stable")
    g = d.groupby(["GVKEY", "datadate"], sort=False).first().reset_index()
    if not has_cur:
        g["cur"] = "USD"
    else:
        g["cur"] = g["curncdq"].fillna("CAD")
        g = g.drop(columns=["curncdq"])
    return g.drop(columns=["prio", "order"])


def main():
    qm = load_q("ccm_quarterly.parquet", False)
    qd = load_q("ccm_quarterly_d1.parquet", True)
    d1set = set(qd["GVKEY"].unique())
    q = pd.concat([qm[~qm["GVKEY"].isin(d1set)], qd], ignore_index=True)
    q["GVKEY"] = q["GVKEY"].astype("int64")
    q["idx"] = (4 * q["fyearq"] + q["fqtr"]).astype("int64")
    q["rdq"] = pd.to_datetime(q["rdq"], errors="coerce")
    q["dm"] = month_idx(q["datadate"])
    ok = q["rdq"].notna() & (q["rdq"] >= q["datadate"])
    q["um"] = np.where(ok, month_idx(q["rdq"].fillna(q["datadate"])), q["dm"] + 4).astype("int64")

    q = q.sort_values(["GVKEY", "idx", "datadate"]).reset_index(drop=True)
    i = q.groupby("GVKEY").cumcount()
    q["pos"] = (i + (q["idx"] - i).groupby(q["GVKEY"]).cummax()).astype("int64")
    q["key"] = q["idx"] * 100000 + (q["datadate"] - pd.Timestamp("1900-01-01")).dt.days
    q["key"] = q["key"].astype("int64")

    # FX
    fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
    fx = fx[fx["exratm"].notna()]
    fx["dm"] = month_idx(pd.to_datetime(fx["datadate"]))
    fx = fx.groupby(["dm", "tocurm"], sort=False)["exratm"].first().reset_index()
    usd = fx[fx["tocurm"] == "USD"][["dm", "exratm"]].rename(columns={"exratm": "r_usd"})
    oth = fx.rename(columns={"tocurm": "cur", "exratm": "r_c"})
    q = q.merge(usd, on="dm", how="left").merge(oth, on=["dm", "cur"], how="left")
    q["fx"] = np.where(q["cur"] == "USD", 1.0, q["r_usd"] / q["r_c"])
    q.loc[~np.isfinite(q["fx"]), "fx"] = np.nan

    # lags
    for j in (1, 2, 3):
        l = q[["GVKEY", "pos", "niq", "um"]].copy()
        l["pos"] = l["pos"] + j
        l = l.rename(columns={"niq": f"ni{j}", "um": f"um{j}"})
        q = q.merge(l, on=["GVKEY", "pos"], how="left")

    # link / panel
    link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
    link["cn"] = link["cusip"].astype(str).str.strip().str.upper()
    link["tm"] = month_idx(link["date"])
    link["gv"] = link["gvkey"].astype("Int64")
    panel = link.loc[link["gv"].notna(), ["gv", "tm"]].drop_duplicates()
    panel["GVKEY"] = panel["gv"].astype("int64")
    panel = panel[["GVKEY", "tm"]].sort_values("tm").reset_index(drop=True)

    r = q[["GVKEY", "um", "key"]].sort_values(["um"]).reset_index(drop=True)
    r = r.sort_values(["GVKEY", "um"], kind="stable")
    r["ck"] = r.groupby("GVKEY")["key"].cummax()
    r = r.sort_values("um", kind="stable").reset_index(drop=True)
    p = pd.merge_asof(panel, r[["GVKEY", "um", "ck"]], left_on="tm", right_on="um",
                      by="GVKEY", direction="backward")
    p = p[p["ck"].notna()].copy()
    p["ck"] = p["ck"].astype("int64")
    qa = q[["GVKEY", "key", "um", "niq", "fx", "ni1", "ni2", "ni3", "um1", "um2", "um3"]].rename(
        columns={"um": "uma"})
    p = p.drop(columns=["um"]).merge(qa, left_on=["GVKEY", "ck"], right_on=["GVKEY", "key"], how="left")
    valid = p["tm"] <= p["uma"] + 5
    for j in (1, 2, 3):
        valid &= p[f"um{j}"] <= p["tm"]
    s = p["niq"] + p["ni1"] + p["ni2"] + p["ni3"]
    p["S"] = np.where(valid, s * p["fx"], np.nan)
    p = p[["GVKEY", "tm", "S"]]

    # equity
    eq = pd.read_parquet(IN + "supplied_equity.parquet", columns=["cusip", "date", "mcap"])
    eq["cn"] = eq["cusip"].astype(str).str.strip().str.upper()
    eq["tm"] = month_idx(eq["date"])
    eq = eq.drop_duplicates(["cn", "tm"])[["cn", "tm", "mcap"]]

    out = link[["cusip", "cn", "date", "tm", "gv"]].copy()
    out["GVKEY"] = out["gv"].astype("float64")
    p["GVKEY"] = p["GVKEY"].astype("float64")
    out = out.merge(eq, on=["cn", "tm"], how="left").merge(p, on=["GVKEY", "tm"], how="left")
    mc = out["mcap"]
    val = out["S"] / (mc / 1000.0)
    val = val.where(mc.notna() & (mc != 0))
    val = val.replace([np.inf, -np.inf], np.nan)
    res = pd.DataFrame({
        "cusip": out["cusip"].astype(str),
        "date": (out["date"].dt.to_period("M").dt.to_timestamp() + pd.offsets.MonthEnd(0)).astype("datetime64[ns]"),
        "value": val.astype("float64"),
        "cn": out["cn"],
    })
    res = res.drop_duplicates(["cn", "date"]).drop(columns="cn")
    import os
    os.makedirs("/output", exist_ok=True)
    res.to_parquet("/output/result.parquet", index=False)


main()
