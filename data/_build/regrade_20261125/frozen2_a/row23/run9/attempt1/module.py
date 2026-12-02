import numpy as np
import pandas as pd

IN = "/inputs/"


def midx(s):
    d = pd.to_datetime(s, errors="coerce")
    return (d.dt.year.astype("float64") * 12 + d.dt.month.astype("float64") - 1)


def fx_table():
    fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
    fx = fx[fx.tocurm.isin(["USD", "CAD"])].copy()
    fx["m"] = midx(fx.datadate)
    fx = fx[fx["m"].notna()]
    fx["m"] = fx["m"].astype("int64")
    p = fx.pivot_table(index="m", columns="tocurm", values="exratm", aggfunc="last")
    r = (p["USD"] / p["CAD"]).rename("cad_usd").reset_index()
    r["m"] = r["m"].astype("int64")
    return r.rename(columns={"m": "fxm"})


def select_newest(df, usable_col, dd_col):
    df = df.sort_values(["gvkey", usable_col, dd_col])
    df = df.drop_duplicates(["gvkey", usable_col], keep="last").copy()
    df["cm"] = df.groupby("gvkey")[dd_col].cummax()
    df = df[df[dd_col] == df["cm"]].drop(columns="cm")
    return df


def build_debt(kind, fx):
    if kind == "A":
        cols = ["GVKEY", "LINKPRIM", "datadate", "dlc", "dltt"]
        a = pd.read_parquet(IN + "ccm_annual.parquet", columns=cols)
        a["cur"] = "USD"
        b = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=cols + ["curncd"])
        b["cur"] = b["curncd"].fillna("CAD")
        b = b.drop(columns="curncd")
        a["src"] = 0
        b["src"] = 1
        df = pd.concat([a, b], ignore_index=True)
        df["debt"] = df["dlc"] + df["dltt"]
        df["pr"] = df["LINKPRIM"].map({"P": 0, "C": 1, "J": 2, "N": 3}).fillna(4)
        df["rdq"] = None
    else:
        cols = ["GVKEY", "datadate", "rdq", "dlttq"]
        a = pd.read_parquet(IN + "ccm_quarterly.parquet", columns=cols + ["dlcq"])
        a["cur"] = "USD"
        b = pd.read_parquet(IN + "ccm_quarterly_d1.parquet", columns=cols + ["curncdq"])
        b["cur"] = b["curncdq"].fillna("CAD")
        b = b.drop(columns="curncdq")
        b["dlcq"] = np.nan
        a["src"] = 0
        b["src"] = 1
        df = pd.concat([a, b], ignore_index=True)
        df["debt"] = df["dlcq"] + df["dlttq"]
        df["pr"] = 0
    df = df.rename(columns={"GVKEY": "gvkey"})
    df["gvkey"] = df["gvkey"].astype("int64")
    ddf = midx(df["datadate"])
    df = df[ddf.notna()].copy()
    df["dd"] = ddf[ddf.notna()].astype("int64")
    df["ok"] = df["debt"].notna().astype(int)
    df = df.sort_values(["gvkey", "dd", "src", "ok", "pr"], ascending=[True, True, True, False, True])
    df = df.drop_duplicates(["gvkey", "dd"], keep="first")
    df = df.merge(fx, left_on="dd", right_on="fxm", how="left")
    rate = np.where(df["cur"] == "USD", 1.0, np.where(df["cur"] == "CAD", df["cad_usd"], np.nan))
    df["debt"] = df["debt"] * rate * 1000.0  # millions -> thousands USD
    if kind == "A":
        df["usable"] = (df["dd"] + 6).astype("int64")
        df["maxage"] = 11
    else:
        rd = pd.to_datetime(df["rdq"], errors="coerce")
        dd_date = pd.to_datetime(df["datadate"], errors="coerce")
        use_r = (rd.notna() & (rd >= dd_date)).to_numpy()
        rm = (rd.dt.year.astype("float64") * 12 + rd.dt.month.astype("float64") - 1).to_numpy()
        usable = np.where(use_r, rm, (df["dd"] + 4).to_numpy().astype("float64"))
        df["usable"] = usable.astype("int64")
        df["maxage"] = 5
    df = df[["gvkey", "dd", "usable", "debt", "maxage"]].copy()
    df = select_newest(df, "usable", "dd")
    df["usable"] = df["usable"].astype("int64")
    return df.rename(columns={"debt": "debt_" + kind, "usable": "u_" + kind, "maxage": "mx_" + kind})


def attach(base, tab, kind):
    tab = tab.sort_values("u_" + kind).copy()
    base = base.sort_values("m").copy()
    base["m"] = base["m"].astype("int64")
    base["gvkey"] = base["gvkey"].astype("int64")
    tab["gvkey"] = tab["gvkey"].astype("int64")
    tab["u_" + kind] = tab["u_" + kind].astype("int64")
    out = pd.merge_asof(base, tab[["gvkey", "u_" + kind, "debt_" + kind, "mx_" + kind]],
                        left_on="m", right_on="u_" + kind, by="gvkey", direction="backward")
    age = out["m"] - out["u_" + kind]
    out.loc[age > out["mx_" + kind], "debt_" + kind] = np.nan
    return out.drop(columns=["u_" + kind, "mx_" + kind])


def main():
    link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
    link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
    link["m"] = midx(link["date"]).astype("int64")
    link = link[["cusip", "m", "gvkey"]].drop_duplicates(["cusip", "m"])

    eq = pd.read_parquet(IN + "supplied_equity.parquet")
    eq["cusip"] = eq["cusip"].astype(str).str.strip().str.upper()
    eq["m"] = midx(eq["date"]).astype("int64")
    eq = eq.drop_duplicates(["cusip", "m"])[["cusip", "m", "mcap", "sd_E", "mu_E"]]

    base = eq.merge(link, on=["cusip", "m"], how="left")
    base["gvkey"] = base["gvkey"].astype("Int64")
    has = base["gvkey"].notna()
    keyed = base[has].copy()
    keyed["gvkey"] = keyed["gvkey"].astype("int64")

    fx = fx_table()
    keyed = attach(keyed, build_debt("A", fx), "A")
    keyed = attach(keyed, build_debt("Q", fx), "Q")
    keyed["debt"] = keyed["debt_Q"].where(keyed["debt_Q"].notna(), keyed["debt_A"])

    res = base[["cusip", "m", "mcap", "sd_E", "mu_E"]].copy()
    res = res.merge(keyed[["cusip", "m", "debt"]], on=["cusip", "m"], how="left")

    E = res["mcap"].astype(float)
    F = res["debt"].astype(float)
    sE = res["sd_E"].astype(float)
    mu = res["mu_E"].astype(float)
    valid = (E > 0) & (F > 0) & (sE > 0) & mu.notna()
    Ev = E.where(valid)
    Fv = F.where(valid)
    V = Ev + Fv
    sV = Ev / V * sE + Fv / V * (0.05 + 0.25 * sE)
    dd = (np.log(V / Fv) + mu - 0.5 * sV ** 2) / sV
    dd = dd.replace([np.inf, -np.inf], np.nan)

    y = (res["m"] // 12).astype("int64")
    mo = (res["m"] % 12 + 1).astype("int64")
    date = pd.to_datetime(pd.DataFrame({"year": y, "month": mo, "day": 1})) + pd.offsets.MonthEnd(0)
    out = pd.DataFrame({"cusip": res["cusip"].astype(str), "date": date.astype("datetime64[ns]"),
                        "value": dd.astype("float64")})
    out = out.drop_duplicates(["cusip", "date"])
    import os
    os.makedirs("/output", exist_ok=True)
    out.to_parquet("/output/result.parquet", index=False)


main()
