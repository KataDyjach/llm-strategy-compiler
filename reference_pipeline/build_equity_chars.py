"""
CRSP-derived characteristics, and the equity inputs the accounting build needs.

Builds rows 7, 9 and 10 of the specification, plus two columns consumed by
Distance-to-default (row 23) and one by Book-to-price and Market leverage.

  row 7   Mom. 6m equity    cumulative stock return from t-5 to t-1
  row 9   Equity market cap CRSP MthCap summed over the company's equity classes
                            (PERMCO)
  row 10  Equity volatility sd of the daily equity return in excess of the
                            CRSP value-weighted index, beta imposed at one,
                            over the 180 calendar days preceding and EXCLUDING
                            month end t, no minimum, annualised
                            by sqrt(252)
  also    sd_E              Bharath-Shumway sigma_E: annualised sd of DAILY equity
                            prior 12 months, which is the sigma_E that
                            Bharath and Shumway (2008) specify, "the
                            annualized percent standard deviation of returns
                            ... estimated from the prior year stock return
                            data for each month"
  also    mu_E              the firm's own equity return over the previous
                            year, which is their naive mu, equation (11)

Campbell and Taksler (2003) supply every part of row 10 except the sqrt(252):
"we compute the mean and standard deviation of daily excess returns, relative
to the CRSP value-weighted index, for each firm's equity over the 180 days
preceding (not including) the bond transaction date. Thus we avoid estimating
betas for individual firms on the market index, effectively imposing a beta of
one (and an alpha of zero) in the market model." They state no minimum
observation count; no minimum is the primary, with 60 and 100
as comparison columns (eq_vol_min60, eq_vol_min100).

Run:  python3 reference_pipeline/build_equity_chars.py
Out:  data/equity_chars.parquet   (cusip, date, permno, permco, mcap [firm, summed over
      the company's equity classes], mcap_security, n_classes, mom6_eq,
                                   eq_vol, eq_vol_min100, sd_E, mu_E)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from pathlib import Path

DATA = Path("data")
OUT = DATA / "equity_chars.parquet"
CRSP_M = DATA / "CRSP Quarterly Update Stock - Version 2 Monthly Stock File .csv"
CRSP_D = DATA / "CRSPQuarterly UpdateStock - Version 2 Daily Stock File.csv"
IDX_D = DATA / "CRSP Daily Stock Market Indexes (NYSE:AMEX:NASDAQ:ARCA).csv"

VOL_DAYS = 180        # Campbell and Taksler, "180 days preceding (not including)"
# NO MINIMUM is the primary. Campbell and Taksler state none,
# and neither do Ang-Hodrick-Xing-Zhang, Bali-Cakici-Whitelaw, Vassalou-Xing,
# or Chen and Zimmermann's paper. A minimum exists only in various people's
# CODE and the value varies with no principle behind it: 15 of 21 days in one
# place, 100 of 252 in another, 60 of 250 in the WRDS macro. Since the
# characteristic is cross-sectionally ranked, a noisy estimate lands somewhere
# in the ranking rather than blowing up a level. 60 and 100 are built
# alongside as comparison runs, and the observation count is exported so the
# distribution can be reported rather than asserted.
EQVOL_MIN = 2           # Equity volatility (row 10): the arithmetic minimum for a sd, i.e. no minimum.
                        # EQVOL_* names, so they cannot be confused with bond volatility's minimum in build_monthly_chars.py
EQVOL_MIN_60 = 60
EQVOL_MIN_ALT = 100
MOM_SKIP = 1          # 6-2 momentum: cumulate t-5 to t-1
MOM_LEN = 5
MOM_MIN_ALT = 3       # comparison column mom6_eq_min3: minimum 3 of 5, for all four momentum rows


def main() -> None:
    link = pq.read_table(DATA / "bond_firm_link.parquet",
                         columns=["cusip", "date", "permno", "permco"]).to_pandas()
    link["date"] = pd.to_datetime(link["date"]) + pd.offsets.MonthEnd(0)
    link["permno"] = pd.to_numeric(link["permno"], errors="coerce")
    link["permco"] = pd.to_numeric(link["permco"], errors="coerce")
    need = set(link["permno"].dropna().astype(int))
    need_pc = set(link["permco"].dropna().astype(int))
    print(f"bond-months {len(link):,}   distinct permnos needed {len(need):,}   permcos {len(need_pc):,}")

    # ------------------------------------------------------- monthly equity
    # The main extract plus every supplementary extract with the same layout
    # (the link names 2,981 permnos, the main monthly extract holds
    # 2,566 and the extra-11 file was never read; the missing permnos are listed
    # in data/_build/ so that
    # a further WRDS pull can be dropped in as another "*extra*" file).
    # The firm's market capitalisation
    # is MthCap summed over every equity security of the same CRSP company (PERMCO) in the
    # month, so the rows of the OTHER share classes are read as well (every row whose
    # PERMCO is a linked company). SecurityType, where the file carries it, keeps equity
    # securities only (EQTY); the extra files without it hold the classes pulled for this.
    keep = []
    for f in [CRSP_M] + sorted(DATA.glob("*Monthly Stock File*extra*.csv")):
        cols = pd.read_csv(f, nrows=0).columns
        use = ["PERMNO", "PERMCO", "MthCalDt", "MthCap", "MthRet"] + (["SecurityType"] if "SecurityType" in cols else [])
        for ch in pd.read_csv(f, usecols=use, chunksize=500_000):
            ch = ch[ch["PERMNO"].isin(need) | ch["PERMCO"].isin(need_pc)]
            if "SecurityType" not in ch.columns:
                ch["SecurityType"] = "EQTY"
            if len(ch):
                keep.append(ch)
    m = pd.concat(keep, ignore_index=True)
    _absent = need - set(m["PERMNO"].unique())
    print(f"permnos named by the link but absent from every CRSP monthly extract: "
          f"{len(_absent):,} (their bond-months lose all equity characteristics)")
    m["date"] = pd.to_datetime(m["MthCalDt"]) + pd.offsets.MonthEnd(0)
    m = m.sort_values(["PERMNO", "date"]).drop_duplicates(["PERMNO", "date"])
    m["MthRet"] = pd.to_numeric(m["MthRet"], errors="coerce")
    m["MthCap"] = pd.to_numeric(m["MthCap"], errors="coerce")
    print(f"CRSP monthly rows for those permnos and their companies {len(m):,}")
    # firm market cap by (PERMCO, month): the sum over the company's equity securities
    _eq = m[m["SecurityType"].fillna("EQTY").eq("EQTY") & m["MthCap"].gt(0)]
    firm = (_eq.groupby(["PERMCO", "date"])
               .agg(mcap_firm=("MthCap", "sum"), n_classes=("PERMNO", "nunique")).reset_index())
    print(f"  company-months with two or more equity classes: "
          f"{int((firm.n_classes >= 2).sum()):,} of {len(firm):,}")
    m = m[m["PERMNO"].isin(need)].copy()     # the linked securities carry the return-based rows

    g = m.groupby("PERMNO", sort=False)
    # 6-2 momentum: the SUM of r over t-5..t-1 of the column dated t (summed, not compounded; the compounded
    # version is the comparison column mom6_eq_comp).
    # pipeline.py shifts it one month like every characteristic, so the return
    # of t+1 is predicted by t-5..t-1 and month t is skipped.
    m["mom6_eq"] = g["MthRet"].transform(lambda s: s.rolling(MOM_LEN, min_periods=MOM_LEN).sum().shift(MOM_SKIP))
    m["mom6_eq_comp"] = np.expm1(
        g["MthRet"].transform(lambda s: np.log1p(s).rolling(MOM_LEN, min_periods=MOM_LEN)
                              .sum().shift(MOM_SKIP)))
    # Comparison column (row 7 leg): at least MOM_MIN_ALT of the five months, the
    # return sum scaled by 5/k. The
    # primary above requires all five months.
    _ls = g["MthRet"].transform(lambda s: s.rolling(MOM_LEN, min_periods=MOM_MIN_ALT).sum())   # summed (16 Oct)
    _k = g["MthRet"].transform(lambda s: s.rolling(MOM_LEN, min_periods=MOM_MIN_ALT).count())
    m["mom6_eq_min3"] = (_ls * (MOM_LEN / _k)).groupby(m["PERMNO"]).shift(MOM_SKIP)
    # Bharath and Shumway sigma_E and naive mu, both on the prior twelve months.
    # sd_E_monthly is the COMPARISON run. The primary sd_E is built from DAILY
    # returns further down, because Bharath and Shumway (2008) Section 3 says
    # verbatim: "We begin by examining all firms in the intersection of the
    # Compustat Industrial file - Quarterly data and CRSP daily stock return for
    # NYSE, AMEX and NASDAQ stocks between 1980 and 2003", and "sigma_E is the
    # annualized percent standard deviation of returns and is estimated from the
    # prior year stock return data for each month". Daily data, one-year window,
    # rolled monthly.
    m["sd_E_monthly"] = g["MthRet"].transform(
        lambda s: s.rolling(12, min_periods=9).std()) * np.sqrt(12.0)
    # Bharath and Shumway's naive mu is the stock
    # return over the previous YEAR. With a minimum of 9 of the 12 months, a
    # k-month compounded return is scaled to a year, (1 + R_k)^(12/k) - 1, so a
    # firm with a missing month is not handed a smaller mu for a shorter span.
    _lr = g["MthRet"].transform(lambda s: np.log1p(s).rolling(12, min_periods=9).sum())
    _k = g["MthRet"].transform(lambda s: s.rolling(12, min_periods=9).count())
    m["mu_E"] = np.expm1(_lr * (12.0 / _k))
    print(f"  mom6_eq present {100*m.mom6_eq.notna().mean():5.1f}%   "
          f"sd_E_monthly {100*m.sd_E_monthly.notna().mean():5.1f}%")

    # --------------------------------------------------------- daily equity
    idx = pd.read_csv(IDX_D, usecols=["dlycaldt", "vwretd"])
    idx["d"] = pd.to_datetime(idx["dlycaldt"])
    idx = idx.set_index("d")["vwretd"]
    print(f"CRSP daily index {len(idx):,} days, "
          f"{idx.index.min():%Y-%m-%d} to {idx.index.max():%Y-%m-%d}")

    keep = []
    for f in [CRSP_D] + sorted(DATA.glob("*Daily Stock File*extra*.csv")):
        for ch in pd.read_csv(f, usecols=["PERMNO", "DlyCalDt", "DlyRet"],
                              chunksize=2_000_000):
            ch = ch[ch["PERMNO"].isin(need)]
            ch = ch.dropna(subset=["DlyRet"])
            if len(ch):
                keep.append(ch)
    d = pd.concat(keep, ignore_index=True)
    d["d"] = pd.to_datetime(d["DlyCalDt"])
    d["DlyRet"] = pd.to_numeric(d["DlyRet"], errors="coerce")
    d["exc"] = d["DlyRet"] - d["d"].map(idx)
    d = (d.dropna(subset=["exc"]).sort_values(["PERMNO", "d"])
          .drop_duplicates(["PERMNO", "d"]))          # repeated days in the extra files count once
    print(f"CRSP daily rows for those permnos {len(d):,}")

    # 180 CALENDAR days, so a time-based window rather than an observation
    # count. min_periods enforces the observation floor separately.
    def _roll(s: pd.Series, mn: int) -> pd.Series:
        return s.rolling(f"{VOL_DAYS}D", min_periods=mn).std()

    parts = []
    for pn, sub in d.groupby("PERMNO", sort=False):
        s = sub.set_index("d")["exc"]
        # Bharath and Shumway sigma_E: TOTAL daily return, not the excess used
        # by Equity volatility, over a 365-CALENDAR-day window, annualised by
        # sqrt(252). Minimum 100 observations, which is about 40% of a trading
        # year and the same floor Campbell and Taksler's alternative uses.
        r = sub.set_index("d")["DlyRet"]
        parts.append(pd.DataFrame({
            "PERMNO": pn, "d": s.index,
            "vall": _roll(s, EQVOL_MIN).values,
            "v60": _roll(s, EQVOL_MIN_60).values,
            "v100": _roll(s, EQVOL_MIN_ALT).values,
            "sdE": r.rolling("365D", min_periods=100).std().values,
            "nobs": s.rolling(f"{VOL_DAYS}D", min_periods=1).count().values}))
    dv = pd.concat(parts, ignore_index=True)
    dv[["vall", "v60", "v100", "sdE"]] *= np.sqrt(252.0)

    # EXCLUSIVE of month end t: take the last trading day STRICTLY BEFORE the
    # month end, which is what "preceding (not including)" requires.
    grid = m[["PERMNO", "date"]].copy()
    grid["cut"] = grid["date"] - pd.Timedelta(days=1)
    dv = dv.sort_values(["d", "PERMNO"])
    grid = grid.sort_values(["cut", "PERMNO"])
    vol = pd.merge_asof(grid, dv, left_on="cut", right_on="d", by="PERMNO",
                        direction="backward", tolerance=pd.Timedelta(days=10))
    m = m.merge(vol[["PERMNO", "date", "vall", "v60", "v100", "sdE", "nobs"]],
                on=["PERMNO", "date"], how="left")
    m = m.rename(columns={"vall": "eq_vol", "v60": "eq_vol_min60",
                          "v100": "eq_vol_min100", "sdE": "sd_E",
                          "nobs": "eq_vol_nobs"})
    print(f"  sd_E (daily, Bharath-Shumway) present "
          f"{100*m.sd_E.notna().mean():5.1f}%   "
          f"median {m.sd_E.median():.4f}   "
          f"monthly comparison median {m.sd_E_monthly.median():.4f}")
    print(f"  eq_vol present  {100*m.eq_vol.notna().mean():5.1f}%   "
          f"(min 60 {100*m.eq_vol_min60.notna().mean():5.1f}%, "
          f"min 100 {100*m.eq_vol_min100.notna().mean():5.1f}%)")
    q = m["eq_vol_nobs"].dropna()
    if len(q):
        print("  observations inside the 180-day window: "
              + "  ".join(f"p{p}={q.quantile(p/100):.0f}" for p in (1, 5, 25, 50)))

    # ------------------------------------------------------------ attach
    out = link.merge(m[["PERMNO", "date", "MthCap", "mom6_eq", "mom6_eq_comp", "mom6_eq_min3", "eq_vol",
                        "eq_vol_min60", "eq_vol_min100", "eq_vol_nobs",
                        "sd_E", "sd_E_monthly", "mu_E"]],
                     left_on=["permno", "date"], right_on=["PERMNO", "date"],
                     how="left").rename(columns={"MthCap": "mcap_security"})
    # row 9 (and rows 4, 8, 16, 23 through it): the FIRM's market cap, summed over the
    # company's equity classes; the linked class alone is kept as mcap_security
    out = out.merge(firm.rename(columns={"PERMCO": "permco"}), on=["permco", "date"], how="left")
    out["mcap"] = out["mcap_firm"].fillna(out["mcap_security"])
    _multi = out["n_classes"].ge(2) & out["mcap"].notna()
    print(f"  bond-months whose company has two or more classes that month: {int(_multi.sum()):,} "
          f"(firm cap over the linked class: median "
          f"{(out.loc[_multi, 'mcap'] / out.loc[_multi, 'mcap_security']).median():.3f})")
    out = out[["cusip", "date", "permno", "permco", "mcap", "mcap_security", "n_classes", "mom6_eq",
               "mom6_eq_comp", "mom6_eq_min3", "eq_vol", "eq_vol_min60", "eq_vol_min100", "eq_vol_nobs", "sd_E",
               "sd_E_monthly", "mu_E"]]
    assert len(out) == len(link), "row count changed"
    assert out.duplicated(["cusip", "date"]).sum() == 0, "duplicate bond-months"

    print("\ncoverage as a share of ALL bond-months:")
    for c in ["mcap", "mom6_eq", "eq_vol", "sd_E", "sd_E_monthly", "mu_E"]:
        print(f"  {c:<14}{100*out[c].notna().mean():6.2f}%")
    print("\nlevels, for a sanity check:")
    print(out[["mcap", "mom6_eq", "eq_vol", "sd_E", "sd_E_monthly", "mu_E"]]
          .describe().T[["mean", "50%", "std"]].round(4).to_string())

    out.to_parquet(OUT, index=False, compression="zstd")
    print(f"\nwrote {OUT}  rows {len(out):,}")


if __name__ == "__main__":
    main()
