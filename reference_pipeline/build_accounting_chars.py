"""
Compustat-derived characteristics, and the two ratios that mix Compustat with CRSP.

Builds rows 4, 5, 8, 11, 15, 16, 17, 19, 20, 21 and 23 of the specification.

EVERY lower-frequency figure reaches the monthly panel as a STEP FUNCTION: the
most recent fiscal period whose availability lag has already elapsed is held
constant until the next one qualifies. Implemented with merge_asof on an
explicit `avail` date, direction backward, so a value can never be used before
it was available. Nothing is interpolated.

Availability lags, and where each comes from:
  annual items    6 months after datadate. Gu, Kelly and Xiu (2020) fn 30,
                  "annual with at least 6 months lag"; and Israel, Palhares
                  and Richardson Table A.1, "assuming a six-month lag for the
                  release of financial statement information".
  quarterly items rdq, the Compustat report date, where it exists; where it
                  does not, 4 months after the quarter end (the Gu, Kelly and
                  Xiu quarterly lag), for Earnings-to-price and Turnover
                  volatility alike.
  Profitability   the annual rule above, like every annual item.

Book equity at or below zero: every ratio over book equity (Book leverage, the
financial branches of Profitability and so of Profitability change, Book-to-price) is missing where that book equity is
at or below zero, through positive_be(); tests/test_nbe_2026_10_18.py covers every such ratio.

PRESENTATION FORMATS. Compustat splits a financial firm's annual record across
two rows: the INDL presentation carries sale and ni, the FS presentation
carries xt. Every annual item here is coalesced across both rows of the same
(gvkey, fyear) before anything is computed, which is what makes xt available
for financials at all. Where both rows carry an item (revt, dlc, dltt, dp, invt
differ between the two presentations on many such firm-years), the INDL row's
value is taken, as WRDS's guidance, Jensen, Kelly and Pedersen's code and Chen and
Zimmermann's code do. The file has no indfmt
column, so the presentation is inferred per row: cogs present = INDL, else xt
present = FS, else neither (ranked last); the presentation is ordered before the
row's date (coalesce_presentations()). Taking the first row in file order instead
would take FS on 1,385 firm-years (data/_build/measure_indfmt_2026-10-06.log).

SHORT-TERM DEBT IN THE DEFAULT POINT (row 23). Bharath and Shumway's face value of
debt is F = dlc + 0.5 dltt, read from the quarterly file. Where a quarter carries
dlttq but no dlcq (the Canadian-dollar D1 quarterly extract has no dlcq column at
all; a few US-dollar quarters leave it blank), the ANNUAL dlc stands in for dlcq:
the latest annual record usable at the month, under the rule of every annual item
(datadate + 6 months, held for ANNUAL_MAX_AGE monthly rows), in the same reporting
currency. Without this a missing dlcq would count as zero, and F would be half of
long-term debt for those firms.

Run:  python3 reference_pipeline/build_accounting_chars.py
Out:  data/accounting_chars.parquet
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from pathlib import Path

DATA = Path("data")
OUT = DATA / "accounting_chars.parquet"
CCM_A = DATA / "CRSP:Compustat Merged - Fundamentals Annual(vol3).csv"
CCM_Q = DATA / "CRSP:Compustat Merged Database - Fundamentals Quarterly(vol2).csv"
BANK_A = DATA / "CRSP:Compustat Merged Database - Bank Annual.csv"
# Canadian accounts: the accounts of the Canadian issuers our CCM extracts miss
# (pulled with the screen Currency = USD), 44 gvkeys, reported in Canadian dollars, plus
# Compustat's monthly exchange-rate table. Amounts that meet a US-dollar figure (rows 4, 8,
# 11, 16, 23) are converted at the month of the fiscal period end; ratios of two Compustat
# items (rows 5, 15, 17, 19, 20, 21) are left in the reporting currency, which cancels.
D1_A = DATA / "CCM Fundamentals Annual(D1_44_GVKEY).csv"
D1_Q = DATA / "CCM Fundamentals Quarterly(D1_44_GVKEY).csv"
D1_B = DATA / "CCM Bank Annual(D1_44_GVKEY).csv"
FX = DATA / "Compustat Exchange Rates Monthly(CAD USD GBP).csv"

TURNOVER_Q = 80 # quarters over which the turnover standard deviation is formed (DNR)
TURNOVER_MIN = 10
TURNOVER_SMOOTH = 4  # then averaged over the last 4 quarterly values (DNR Table A.1 row 53)
TURNOVER_Q_OLD = 20  # comparison column turn_vol_20q
# How long a record stays in use after it first becomes usable: an annual record for 12 monthly
# rows (so at most 18 months after the fiscal year end), a quarterly record for 6. After that the
# items are missing until the next record qualifies, instead of being held indefinitely.
ANNUAL_MAX_AGE = 12      # months after the record became usable
QUARTERLY_MAX_AGE = 6
# Quarterly timing: 'rdq' = report date, else 4 months. 'gkx' = 4 months after the quarter end for every quarter
# (Gu, Kelly and Xiu 2020, footnote 30) is kept only for comparison smoke builds. Annual records: 6 months in both.
QUARTERLY_TIMING = "rdq"
# Rows 5 Debt-to-EBITDA, 11 Firm total debt, 15 Book leverage, 16 Market leverage and 19 Operating leverage use the
# ANNUAL items. The quarterly versions are built and written as comparison columns <col>_q. FREQ_ROWS maps each
# primary column to its annual column; tests/test_freq_annual_2026_10_17.py covers every entry.
ACCOUNTING_FREQ = "annual"
FREQ_ROWS = {"dte": "dte_annual", "firm_debt": "firm_debt_ann", "bk_lev": "bk_lev_ann",
             "mkt_lev": "mkt_lev_ann", "op_lev": "op_lev_ann"}
if os.environ.get("ACCT_SMOKE") and os.environ.get("ACCT_QTIMING"):   # comparison smoke builds only
    QUARTERLY_TIMING = os.environ["ACCT_QTIMING"]


def _apply_freq(link: pd.DataFrame, freq: str = None) -> pd.DataFrame:
    """Annual frequency for the rows of FREQ_ROWS. Each primary column of FREQ_ROWS holds its quarterly value
    when this is called; that value is copied to <col>_q, and under 'annual' the primary takes the annual column."""
    freq = ACCOUNTING_FREQ if freq is None else freq
    assert freq in ("annual", "quarterly"), freq
    for col, ann in FREQ_ROWS.items():
        link[col + "_q"] = link[col]
        if freq == "annual":
            link[col] = link[ann]
    return link


def _pstk(d: pd.DataFrame) -> pd.Series:
    """
    Preferred stock. Redemption value first, then liquidating value, then par.

    Fama and French's chain, and the one KPP's lineage uses. Measured on our
    own file, `seq - pstk` reproduces `ceq` exactly on 99.61% of rows while
    `seq - pstk_chain` does so on 92.06%, because pstkrv and pstk differ. So
    the chain is the better economic measure of preferred stock, and plain
    pstk is the one Compustat's own identity uses. Both are built; the chain
    is primary and `_pstk_par` is the comparison.
    """
    return d["pstkrv"].fillna(d["pstkl"]).fillna(d["pstk"]).fillna(0.0)


def positive_be(be: pd.Series) -> pd.Series:
    """Book equity at or below zero gives a missing ratio, as
    JKP's code sets book equity <= 0 missing (data/jkp_data, accounting_chars.sas lines 240-244), Fama and French (1992,
    p.441: "we do not include them") and Hou, Xue and Zhang (2020, p.2025: "firms with negative book equity" excluded).
    Removing only a zero would rank a firm with negative equity among the least levered."""
    return be.where(be > 0)


def _pstk_par(d: pd.DataFrame) -> pd.Series:
    """Plain par value, the item in Compustat's own CEQ = SEQ - PSTK identity."""
    return d["pstk"].fillna(0.0)


def be_incl_pstk(d: pd.DataFrame) -> pd.Series:
    """
    Book equity INCLUDING preferred stock. Used by Book-to-price only.

    KPP Appendix A: Book-to-price is "the sum of shareholders' equity and
    preferred stock divided by equity market capitalization".

    NO DOUBLE COUNTING. Compustat's SEQ already contains preferred stock, so
    `seq + pstk` would count it twice and that is an arithmetic error, not a
    reading of the paper. The branch below reaches ONE quantity, book equity
    including preferred, by whichever route the data allows:

        seq present          ->  seq                 (already includes it)
        else ceq present     ->  ceq + preferred     (ceq excludes it, so add)
        else                 ->  at - lt             (total equity, includes it)

    So the addition happens only on the branch where the base excludes
    preferred. That is what makes KPP's phrase "the sum of" do real work
    without double counting.
    """
    be = d["seq"].copy()
    be = be.fillna(d["ceq"] + _pstk(d))
    be = be.fillna(d["at"] - d["lt"])
    return be


def be_excl_pstk(d: pd.DataFrame) -> pd.Series:
    """
    Book equity EXCLUDING preferred stock. Used by Profitability and Book
    leverage.

    KPP Appendix A, twice: "divided by shareholder's equity minus preferred
    stock".

    The words are applied to the same base as be_incl_pstk, in the same order:

        seq present          ->  seq - preferred     (seq includes it, subtract)
        else ceq present     ->  ceq                 (common equity already excludes it)
        else                 ->  at - lt - preferred

    Compustat's CEQ is common equity, so the second branch needs no subtraction.
    SEQ - PSTK and CEQ differ by more than 0.5 million on 6.26% of the firm-years
    carrying both, which is why the order matters and is fixed here. Symmetric
    with be_incl_pstk, and the two never disagree about what preferred stock is.
    """
    be = (d["seq"] - _pstk(d)).copy()
    be = be.fillna(d["ceq"])
    be = be.fillna(d["at"] - d["lt"] - _pstk(d))
    return be


def _debt_sum(a: pd.Series, b: pd.Series) -> pd.Series:
    """a + b where one of the two debt items may be missing (Compustat leaves DLC
    blank for a firm with no short-term debt); missing only where both are."""
    return a.fillna(0.0).add(b.fillna(0.0)).where(a.notna() | b.notna())


def _debt_q(dlttq: pd.Series, dlcq: pd.Series, dlc_annual: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Quarterly total debt dlttq + dlcq in the reporting currency, for rows 5, 11, 15 and 16.

    Where the quarter carries dlttq but no dlcq, the annual dlc usable at the month stands in, as for row 23 (the Canadian quarterly extract has no dlcq column at all). Otherwise a
    missing item counts as zero unless both are missing (_debt_sum). Returns (debt, flag of substituted rows).
    """
    sub = dlcq.isna() & dlttq.notna() & dlc_annual.notna()
    return _debt_sum(dlttq, dlcq.where(~sub, dlc_annual)), sub


def _face_value_q(dlcq: pd.Series, dlttq: pd.Series, dlc_annual: pd.Series,
                  fx_usd_q: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Row 23 face value of debt on the monthly grid, F_q = dlcq + 0.5 dlttq, in USD.

    Where the quarter carries dlttq but no dlcq, the annual dlc usable at the month stands in
    for dlcq; a missing dlcq with no usable annual dlc still
    counts as zero, as _debt_sum does. Returns (F_q, flag), the flag marking the substituted
    rows (the output column dlc_from_annual).
    """
    sub = dlcq.isna() & dlttq.notna() & dlc_annual.notna()
    f_q = _debt_sum(dlcq.where(~sub, dlc_annual), 0.5 * dlttq) * fx_usd_q
    return f_q, sub


def _step(events: pd.DataFrame, grid: pd.DataFrame, cols, max_age_months=None) -> pd.DataFrame:
    """Carry `cols` onto the monthly grid as a step function, keyed on gvkey. A record is used
    from its `avail` date for `max_age_months` monthly rows (None: until the next record).
    """
    # parquet hands back datetime64[ms] while the CSVs parse to [ns];
    # merge_asof demands an exact dtype match on the `on` key.
    e = events.copy()
    e["avail"] = pd.to_datetime(e["avail"]).astype("datetime64[ns]")
    e = e.dropna(subset=["avail", "gvkey"])
    # stable sort: among records available on the same date the later fiscal period wins
    _order = [c for c in ("fyear", "qi") if c in e.columns]
    e = e.sort_values(_order + ["avail"], kind="mergesort").sort_values("avail", kind="mergesort")
    g = grid.copy()
    g["date"] = pd.to_datetime(g["date"]).astype("datetime64[ns]")
    g = g.sort_values("date")
    e2 = e[["gvkey", "avail"] + list(cols)].rename(columns={"avail": "date"})
    e2["_avail"] = e2["date"]
    out = pd.merge_asof(g, e2, on="date", by="gvkey", direction="backward")
    if max_age_months is not None:
        age = ((out["date"].dt.year * 12 + out["date"].dt.month)
               - (out["_avail"].dt.year * 12 + out["_avail"].dt.month))
        out.loc[age >= max_age_months, list(cols)] = np.nan
    # CRITICAL. merge_asof requires the grid sorted by date, so `out` comes
    # back in date order, NOT in the caller's row order. Returning it without
    # reindexing and assigning with .values scrambled every accounting column
    # across bonds. Caught by the step-function look-ahead guard, which saw
    # bk_lev changing 7 times a year instead of once. Reindex to the caller's
    # own index before returning.
    return out.set_index(g.index)[list(cols)].reindex(grid.index)


def _fx_usd_per_unit() -> pd.Series:
    """USD per one unit of each currency by month end, from Compustat's monthly table
    (exratm = units of tocurm per British pound): USD per CAD = exratm(USD) / exratm(CAD)."""
    x = pd.read_csv(FX, usecols=["datadate", "tocurm", "fromcurm", "exratm"])
    x = x[x["fromcurm"].eq("GBP")]
    x["mo"] = (pd.to_datetime(x["datadate"]) + pd.offsets.MonthEnd(0))
    w = x.pivot_table(index="mo", columns="tocurm", values="exratm", aggfunc="first")
    out = {}
    for cur in w.columns:
        out[cur] = (w["USD"] / w[cur]).rename(cur)
    fx = pd.DataFrame(out)          # index month end, columns currency, value USD per unit
    fx["USD"] = 1.0
    return fx


def _read_with_currency(path, usecols, d1_path=None, d1_cur_col=None):
    """Read a CCM file (US-dollar rows) and, where present, its D1 companion (rows in the
    reporting currency, column d1_cur_col); returns the union with a `curcd` column. A D1 row
    is added only for a (gvkey, period) the main file does not have."""
    main = pd.read_csv(path, usecols=lambda c: c in usecols)
    main["curcd"] = "USD"
    if d1_path is None or not d1_path.exists():
        return main
    d1 = pd.read_csv(d1_path, usecols=lambda c: c in usecols or c == d1_cur_col)
    d1 = d1.rename(columns={d1_cur_col: "curcd"})
    for c in usecols:
        if c not in d1.columns:
            d1[c] = np.nan
    # A company that reports in Canadian dollars takes its D1 rows for EVERY period, so no
    # window mixes two currencies; its few US-dollar rows in the main file are dropped.
    main = main[~main["GVKEY"].isin(set(d1["GVKEY"]))]
    print(f"  D1: {d1_path.name}: {len(d1):,} rows added for {d1.GVKEY.nunique()} gvkeys; "
          f"currencies {d1.curcd.value_counts().to_dict()}")
    return pd.concat([main, d1[main.columns]], ignore_index=True)


CRSP_MSF = [DATA / "CRSP Quarterly Update Stock - Version 2 Monthly Stock File .csv"]   # plus the extra-PERMNO files


def crsp_siccd_at_fye(files: list[Path] | None = None) -> pd.DataFrame:
    """CRSP's dated SIC code (SICCD) of each Compustat firm-year: the code the linked security carried in the calendar
    month of datadate. The link is the CCM link valid at datadate (LINKDT <= datadate <= LINKENDDT, LINKPRIM P before
    C); SICCD comes from the CRSP monthly stock files, one value per security and month, a non-positive code counting as
    missing. Returns gvkey (float), datadate, siccd. Used only where Compustat's historical sich is missing (JKP
    main.sas lines 49 to 54, Ken French's industry portfolios)."""
    files = files or (CRSP_MSF + sorted(DATA.glob("Monthly Stock File(*).csv")))
    cols = ("GVKEY", "LPERMNO", "LINKPRIM", "LINKDT", "LINKENDDT", "datadate")
    lk = pd.concat([pd.read_csv(f, usecols=lambda c: c in cols) for f in (CCM_A, D1_A) if f.exists()],
                   ignore_index=True)
    lk["datadate"] = pd.to_datetime(lk["datadate"], errors="coerce")
    lk["LINKDT"] = pd.to_datetime(lk["LINKDT"], errors="coerce")
    lk["LINKENDDT"] = pd.to_datetime(lk["LINKENDDT"].replace("E", "2099-12-31"), errors="coerce") \
        .fillna(pd.Timestamp("2099-12-31"))
    lk = lk[lk["LPERMNO"].notna() & (lk["LINKDT"] <= lk["datadate"]) & (lk["datadate"] <= lk["LINKENDDT"])].copy()
    lk["_prim"] = lk["LINKPRIM"].map({"P": 0, "C": 1}).fillna(2)
    lk = lk.sort_values(["_prim", "LPERMNO"]).drop_duplicates(["GVKEY", "datadate"])
    m = pd.concat([pd.read_csv(f, usecols=lambda c: c in ("PERMNO", "SICCD", "MthCalDt")) for f in files],
                  ignore_index=True)
    m["ym"] = pd.to_datetime(m["MthCalDt"], errors="coerce").dt.to_period("M")
    m["SICCD"] = pd.to_numeric(m["SICCD"], errors="coerce")
    m = m[m["SICCD"] > 0].drop_duplicates(["PERMNO", "ym"])
    lk["ym"] = lk["datadate"].dt.to_period("M")
    out = lk.merge(m[["PERMNO", "ym", "SICCD"]], left_on=["LPERMNO", "ym"], right_on=["PERMNO", "ym"], how="inner")
    return pd.DataFrame({"gvkey": out["GVKEY"].astype("float64"), "datadate": out["datadate"],
                         "siccd": out["SICCD"].astype("float64")})


def presentation_rank(df: pd.DataFrame, indl_col: str, fs_col: str | None = None) -> np.ndarray:
    """The order of Compustat's presentations of one record: the industrial
    row first (indl_col present, 0), then the financial-services row (fs_col present, 1; annual file only, where xt lives), then
    the remaining row (2). The files carry no indfmt column, so the presentation is inferred from these items, as JKP's code
    keeps the INDL row of a duplicated record in both files (accounting_chars.sas lines 357 and 389)."""
    fmt = np.where(df[indl_col].notna(), 0, 2)
    if fs_col is not None:
        fmt = np.where(df[indl_col].notna(), 0, np.where(df[fs_col].notna(), 1, 2))
    return fmt


def coalesce_presentations(a: pd.DataFrame, num: list) -> pd.DataFrame:
    """One record per (GVKEY, fyear) from the annual rows: each item is the first non-missing value, the rows
    ordered by presentation first (the industrial
    row, cogs present, 0; else the financial-services row, xt present, 1; else the remaining row, 2), then by
    datadate, then by file order (stable sort); the record's datadate is the latest of the rows."""
    a = a.copy()
    a["_fmt"] = presentation_rank(a, "cogs", "xt")
    a["_row"] = np.arange(len(a))
    _file = (a.sort_values(["GVKEY", "fyear", "datadate", "_row"], kind="stable")
               .groupby(["GVKEY", "fyear"])["_fmt"].first())
    a = a.sort_values(["GVKEY", "fyear", "_fmt", "datadate", "_row"], kind="stable")
    _new = a.groupby(["GVKEY", "fyear"])["_fmt"].first()
    print(f"  firm-years whose first row is now INDL instead of FS or neither (decision Q): "
          f"{int(((_file != 0) & (_new == 0)).sum()):,}")
    return (a.groupby(["GVKEY", "fyear"], as_index=False)
              .agg({**{c: "first" for c in num}, "datadate": "max", "curcd": "first"}))


def main() -> None:
    fx = _fx_usd_per_unit()
    print(f"exchange rates: {fx.index.min():%Y-%m} to {fx.index.max():%Y-%m}; USD per CAD "
          f"median {fx['CAD'].median():.4f}, last {fx['CAD'].dropna().iloc[-1]:.4f}")
    link = pq.read_table(DATA / "bond_firm_link.parquet",
                         columns=["cusip", "date", "gvkey"]).to_pandas()
    link["date"] = pd.to_datetime(link["date"]) + pd.offsets.MonthEnd(0)
    # float64 throughout: merge_asof requires the `by` key dtypes to match
    # exactly, and the link carries a nullable Int64 while the CSVs load int64.
    link["gvkey"] = pd.to_numeric(link["gvkey"], errors="coerce").astype("float64")
    if os.environ.get("ACCT_SMOKE"):          # 3 per cent of the bonds, for a smoke test in a small memory
        _keep = pd.util.hash_pandas_object(link["cusip"].astype(str), index=False) % 100 < 3
        link = link[_keep.to_numpy()].reset_index(drop=True)
        print("ACCT_SMOKE: 3 per cent of the bonds")
    n0 = len(link)
    print(f"bond-months {n0:,}   with a gvkey {100*link.gvkey.notna().mean():.2f}%")

    # ------------------------------------------------------- annual, coalesced
    _acols = ["GVKEY", "datadate", "fyear", "at", "ceq", "che", "cogs", "dlc", "dltt", "dp",
              "ebitda", "ib", "invt", "lt", "mib", "pstk", "pstkl", "pstkrv", "revt", "sale",
              "seq", "xt", "sic", "sich"]
    a = _read_with_currency(CCM_A, _acols, D1_A, "curncd")
    a["datadate"] = pd.to_datetime(a["datadate"], errors="coerce")
    num = [c for c in a.columns if c not in ("GVKEY", "datadate", "fyear", "curcd")]
    a[num] = a[num].apply(pd.to_numeric, errors="coerce")
    # Two presentations of one firm-year: coalesce_presentations().
    a = coalesce_presentations(a, num)
    # USD per unit of the reporting currency at the fiscal year end (1 for US-dollar rows)
    _mo = a["datadate"] + pd.offsets.MonthEnd(0)
    a["fx_usd"] = [1.0 if c == "USD" else fx[c].get(m, np.nan) if c in fx.columns else np.nan
                   for c, m in zip(a["curcd"], _mo)]
    _cad = a["curcd"].ne("USD")
    print(f"  firm-years in a currency other than USD: {int(_cad.sum()):,} "
          f"({a.loc[_cad, 'GVKEY'].nunique()} gvkeys); rate missing on {int(a.loc[_cad, 'fx_usd'].isna().sum()):,}")
    a = a.rename(columns={"GVKEY": "gvkey"})
    a["gvkey"] = a["gvkey"].astype("float64")
    a["be_incl"] = be_incl_pstk(a)      # Book-to-price
    a["be_excl"] = be_excl_pstk(a)      # Profitability, Book leverage
    a["pstk_x"] = _pstk(a)
    print(f"annual firm-years {len(a):,}   book equity incl. preferred "
          f"{100*a.be_incl.notna().mean():.2f}%   excl. preferred "
          f"{100*a.be_excl.notna().mean():.2f}%")

    # bank total expense, for the financial branch of Profitability
    b = _read_with_currency(BANK_A, ["GVKEY", "datadate", "fyear", "tcoe", "tcor", "dp"], D1_B, "curcd")
    b = b.rename(columns={"GVKEY": "gvkey", "dp": "dp_bank"})
    b["gvkey"] = b["gvkey"].astype("float64")
    b = b.groupby(["gvkey", "fyear"], as_index=False).first()
    a = a.merge(b[["gvkey", "fyear", "tcoe"]], on=["gvkey", "fyear"], how="left")
    a["is_bank"] = a["tcoe"].notna()
    # The industry that decides the Profitability branch is Compustat's
    # HISTORICAL code `sich` (the SIC the firm carried in that fiscal year)
    # where present, else CRSP's dated SICCD of the linked security in the
    # month of datadate (crsp_siccd_at_fye). Compustat's header `sic` is the
    # current code back-filled over the firm's history, so it is NOT used
    # (JKP main.sas lines 49 to 54 prefer Compustat to CRSP
    # and never use the header code). A firm-year with neither code and no Bank
    # Annual record has an unknown branch and no Profitability. The header-SIC
    # flag is kept only as `is_fin_hdr` for the comparison column prof_sic_hdr.
    a["sich"] = pd.to_numeric(a["sich"], errors="coerce")
    a = a.merge(crsp_siccd_at_fye(), on=["gvkey", "datadate"], how="left")
    a["sic_eff"] = a["sich"].fillna(a["siccd"])
    a["sic_known"] = a["sic_eff"].notna()
    a["sic2"] = a["sic_eff"] // 100
    a["is_fin"] = a["sic2"].between(60, 67)
    a["is_fin_hdr"] = (a["sic"] // 100).between(60, 67)
    print(f"  firm-years without sich {int(a.sich.isna().sum()):,}: CRSP SICCD found "
          f"{int((a.sich.isna() & a.siccd.notna()).sum()):,}, no code {int((~a.sic_known).sum()):,}")
    print(f"  bank rows with tcoe {int(a.is_bank.sum()):,}   "
          f"financial by SIC (sich else CRSP SICCD) {int(a.is_fin.sum()):,}   "
          f"by header sic alone {int(a.is_fin_hdr.sum()):,}   "
          f"sich present {100*a.sich.notna().mean():.1f}%")

    # ---- the annual characteristics ---------------------------------------
    a["firm_debt_rc"] = _debt_sum(a["dltt"], a["dlc"])        # reporting currency, for row 5
    a["firm_debt"] = a["firm_debt_rc"] * a["fx_usd"]            # row 11: an amount, in USD (D1)
    # dte and op_lev are NOT computed here. op_lev and dte divide by the annual EBITDA on the monthly grid; the
    # quarterly version of row 5, (dlttq + dlcq) / oibdpq, is the comparison column dte_q, below.
    # KPP: "Book leverage shareholder's equity and long-/short-term debt and
    # minority interest minus cash and inventories, divided by shareholder's
    # equity minus preferred stock." The numerator's "shareholder's equity" is
    # unqualified, so it is the including-preferred quantity; the denominator
    # is explicitly minus preferred.
    a["bk_lev"] = ((a["be_incl"] + a["firm_debt_rc"] + a["mib"].fillna(0.0)
                    - a["che"] - a["invt"].fillna(0.0))
                   / positive_be(a["be_excl"]))      # book equity <= 0: missing

    # Profitability, three branches. KPP Appendix A: "sales minus
    # cost-of-goods-sold, divided by assets, for nonfinancials; it is sales
    # minus total expenses plus depreciation, divided by shareholder's equity
    # minus preferred stock, for financials."
    den_fin = positive_be(a["be_excl"])                  # book equity <= 0: missing
    # CURRENT ASSETS ARE PRIMARY. KPP's Appendix A says "divided by assets",
    # with no lag; JKP's gp_at, which Kelly and Pruitt's file carries, also divides
    # by the same period's assets. Choi and Kim, whom KPP cite, say "divided by
    # LAGGED assets (Novy-Marx 2013)"; that reading is carried as the comparison
    # column prof_lagat.
    a = a.sort_values(["gvkey", "fyear"])
    # Lags on the FISCAL-YEAR calendar, not by row: a missing fiscal year gives a missing lag.
    _prev = a[["gvkey", "fyear", "at"]].rename(columns={"at": "at_prev"})
    _prev["fyear"] = _prev["fyear"] + 1
    a = a.merge(_prev, on=["gvkey", "fyear"], how="left")
    at_lag = a["at_prev"].replace(0, np.nan)
    prof = (a["revt"] - a["cogs"]) / a["at"].replace(0, np.nan)           # non-fin, total assets of the same year
    prof_lag = (a["revt"] - a["cogs"]) / at_lag                          # non-fin, lagged (comparison)
    prof_bank = (a["revt"] - a["tcoe"] + a["dp"]) / den_fin              # tcoe
    prof_ofin = (a["revt"] - a["xt"] + a["dp"]) / den_fin                # xt
    a["prof"] = np.where(a["is_bank"], prof_bank,
                         np.where(~a["sic_known"], np.nan,
                                  np.where(a["is_fin"], prof_ofin, prof)))
    # comparison column: the branch chosen by the header SIC
    a["prof_sic_hdr"] = np.where(a["is_bank"], prof_bank,
                                 np.where(a["is_fin_hdr"], prof_ofin, prof))
    a["prof"] = pd.to_numeric(a["prof"], errors="coerce")
    a["prof_branch"] = np.where(a["is_bank"], "bank",
                                np.where(~a["sic_known"], "unknown",
                                         np.where(a["is_fin"], "other_financial", "nonfin")))
    # Profitability change: the five-year change in Profitability.
    _p5 = a[["gvkey", "fyear", "prof", "prof_branch"]].rename(
        columns={"prof": "prof_m5", "prof_branch": "prof_branch_m5"})
    _p5["fyear"] = _p5["fyear"] + 5
    a = a.merge(_p5, on=["gvkey", "fyear"], how="left")
    # the fiscal year five years earlier, else missing; missing too where the issuer's branch
    # (non-financial, bank, other financial) differs between the two years, because the two
    # definitions are not comparable
    a["prof_chg"] = (a["prof"] - a["prof_m5"]).where(a["prof_branch"] == a["prof_branch_m5"])
    # the lagged-assets reading (Choi and Kim), as the comparison column
    a["prof_lagat"] = np.where(a["prof_branch"] == "nonfin", prof_lag, a["prof"])

    a["avail"] = a["datadate"] + pd.DateOffset(months=6)
    a["a_datadate"], a["a_avail"] = a["datadate"], a["avail"]     # audit columns: the attached record

    ann_cols = ["be_incl", "be_excl", "pstk_x", "firm_debt", "firm_debt_rc", "bk_lev",
                "dltt", "dlc", "mib", "che", "invt", "ebitda", "at", "revt", "fx_usd", "curcd", "a_datadate", "a_avail"]
    grid = link[["gvkey", "date"]].copy()
    # _step returns a frame reindexed onto grid.index, so these assignments are
    # aligned by INDEX, not by position. link and grid share an index by
    # construction; the assert below is what makes that a checked fact rather
    # than an assumption.
    assert link.index.equals(grid.index), "link and grid indexes have diverged"
    got = _step(a, grid, ann_cols, ANNUAL_MAX_AGE)
    for c in ann_cols:
        link[c] = got[c]
    # ONE availability rule for every
    # annual item, datadate + 6 months. The Novy-Marx end-of-June timing was
    # the rebalancing calendar of the paper that introduced the characteristic,
    # not part of its formula, and holding Profitability up to 17 months stale
    # next to RDQ-timed quarterly items desynchronised a firm's instruments.
    # The June-timed columns prof_june and prof_chg_june were kept for
    # comparison and removed after the measurement (within-month Spearman 0.996 and 0.967).
    got_p = _step(a, grid, ["prof", "prof_chg", "prof_lagat", "prof_branch",
                            "prof_sic_hdr"], ANNUAL_MAX_AGE)
    for c in ["prof", "prof_chg", "prof_lagat", "prof_branch", "prof_sic_hdr"]:
        link[c] = got_p[c]
    print(f"  annual items attached: bk_lev {100*link.bk_lev.notna().mean():5.2f}%  "
          f"prof {100*link.prof.notna().mean():5.2f}%")

    # ------------------------------------------------------------- quarterly
    q = _read_with_currency(CCM_Q, ["GVKEY", "datadate", "fyearq", "fqtr", "rdq", "atq", "revtq",
                                    "niq", "dlcq", "dlttq", "saleq", "cogsq", "oibdpq", "seqq", "ceqq",
                                    "pstkq", "pstkrq", "mibq", "cheq", "invtq", "ltq"], D1_Q, "curncdq")
    q = q.rename(columns={"GVKEY": "gvkey"})
    q["gvkey"] = q["gvkey"].astype("float64")
    q["datadate"] = pd.to_datetime(q["datadate"], errors="coerce")
    q["rdq"] = pd.to_datetime(q["rdq"], errors="coerce")
    for c in ("atq", "revtq", "niq", "dlcq", "dlttq", "saleq", "cogsq", "oibdpq", "seqq", "ceqq", "pstkq", "pstkrq", "mibq", "cheq", "invtq", "ltq"):
        if c not in q.columns:        # the D1 (Canadian) extract may lack an item
            q[c] = np.nan
        q[c] = pd.to_numeric(q[c], errors="coerce")
    _moq = q["datadate"] + pd.offsets.MonthEnd(0)
    q["fx_usd_q"] = [1.0 if c == "USD" else fx[c].get(m, np.nan) if c in fx.columns else np.nan
                     for c, m in zip(q["curcd"], _moq)]
    q = q.dropna(subset=["datadate", "fyearq", "fqtr"])
    # Duplicate (gvkey, datadate) rows (two presentations of one quarter) are merged item by
    # item, the first non-missing value of each, the industrial row (cogsq present) first, then
    # the remaining row, then file order.
    q["_fmt"] = presentation_rank(q, "cogsq")
    q["_row"] = np.arange(len(q))
    q = q.sort_values(["gvkey", "datadate", "_fmt", "_row"], kind="stable")
    _qnum = ["atq", "revtq", "niq", "dlcq", "dlttq", "saleq", "cogsq", "oibdpq", "seqq", "ceqq", "pstkq", "pstkrq", "mibq", "cheq", "invtq", "ltq", "fx_usd_q"]
    q = (q.groupby(["gvkey", "datadate"], as_index=False)
           .agg({**{c: "first" for c in _qnum}, "fyearq": "first", "fqtr": "first",
                 "rdq": "first", "curcd": "first"}))
    # Windows on the FISCAL-QUARTER calendar: every firm is laid on a complete grid of its
    # fiscal quarters, the rolling statistics are formed on that grid, and the grid rows
    # without a record are dropped again, so a missing quarter makes the window missing
    # instead of stretching it further back.
    q["qi"] = (q["fyearq"].astype("int64") * 4 + q["fqtr"].astype("int64"))
    _rng = q.groupby("gvkey")["qi"].agg(["min", "max"])
    _n = (_rng["max"] - _rng["min"] + 1).astype("int64")
    _grid = pd.DataFrame({"gvkey": np.repeat(_rng.index.to_numpy(), _n.to_numpy()),
                          "qi": np.concatenate([np.arange(lo, hi + 1) for lo, hi in zip(_rng["min"], _rng["max"])])})
    q = _grid.merge(q, on=["gvkey", "qi"], how="left").sort_values(["gvkey", "qi"])
    q["_has"] = q["datadate"].notna()

    # Earnings-to-price numerator: Correia, Richardson and Tuna, "net income
    # ('NIQ') from the recent four fiscal quarters".
    q["ni_ttm"] = q.groupby("gvkey")["niq"].transform(
        lambda s: s.rolling(4, min_periods=4).sum())
    # Turnover volatility: KPP, "the quarterly standard deviation of sales
    # divided by assets". CURRENT ASSETS, as for Profitability (row 20): each
    # quarter's sales over the same quarter's total assets, KPP's words with no lag.
    # The lagged-assets version is the comparison column turn_vol_lagat.
    _atq_lag = q.groupby("gvkey")["atq"].shift(1)
    q["turn"] = q["revtq"] / _atq_lag.replace(0, np.nan)
    q["turn_cur"] = q["revtq"] / q["atq"].replace(0, np.nan)
    # PRIMARY: DNR Table A.1 row 53, "the quarterly standard deviation of sales (SALEQ) divided by assets (ATQ). The
    # volatility is computed over 80 quarters, with a minimum required period of 10 quarters. Thereafter, the
    # volatility is averaged (smoothed) over the preceding 4-quarters in a rolling fashion". The same quarter's assets. The 4-quarter average needs all 4 values (pandas' rolling default; DNR state no minimum).
    q["turn_sale"] = q["saleq"] / q["atq"].replace(0, np.nan)
    _sd80 = q.groupby("gvkey")["turn_sale"].transform(
        lambda s: s.rolling(TURNOVER_Q, min_periods=TURNOVER_MIN).std())
    # The mean over the four quarters BEFORE the current one (q-4 .. q-1), DNR's word 'preceding'; the current and three
    # previous quarters (q-3 .. q) is the comparison turn_vol_cur4.
    q["turn_vol_cur4"] = _sd80.groupby(q["gvkey"]).transform(lambda s: s.rolling(TURNOVER_SMOOTH).mean())
    q["turn_vol"] = _sd80.groupby(q["gvkey"]).transform(lambda s: s.shift(1).rolling(TURNOVER_SMOOTH).mean())
    q["turn_vol_20q"] = q.groupby("gvkey")["turn_cur"].transform(      # revtq / atq, 20 quarters (comparison)
        lambda s: s.rolling(TURNOVER_Q_OLD, min_periods=TURNOVER_MIN).std())
    q["turn_vol_lagat"] = q.groupby("gvkey")["turn"].transform(         # lagged assets (comparison)
        lambda s: s.rolling(TURNOVER_Q_OLD, min_periods=TURNOVER_MIN).std())
    # Quarterly EBITDA items. oibdpq is Compustat's quarterly operating income before depreciation,
    # equal to saleq - cogsq - xsgaq (DNR's EBITDA) on 99.30% of firm-quarters where both exist; one quarter, as DNR
    # write it. A zero or negative EBITDA gives a missing ratio, as for the annual item.
    # The EBITDA ratios are formed on the MONTHLY grid below, where a missing dlcq can take the annual dlc
    # usable at the month. Row 20 quarterly for non-financial issuers (comparison column prof_q_nf), and
    # row 21 as its change over 20 fiscal quarters on the fiscal-quarter grid (a missing quarter gives a missing change).
    q["prof_q_nf"] = (q["revtq"] - q["cogsq"]) / q["atq"].replace(0, np.nan)
    q["prof_chg_q_nf"] = q["prof_q_nf"] - q.groupby("gvkey")["prof_q_nf"].shift(20)
    # COMPARISON: trailing four fiscal quarters of each flow, all four required (JKP's ttm macro,
    # accounting_chars.sas l.476), so a quarterly ratio is on the annual scale.
    for _c in ("oibdpq", "saleq", "revtq", "cogsq"):
        q[_c + "_ttm"] = q.groupby("gvkey")[_c].transform(lambda s: s.rolling(4, min_periods=4).sum())
    q["prof_ttm_nf"] = (q["revtq_ttm"] - q["cogsq_ttm"]) / q["atq"].replace(0, np.nan)
    q = q[q["_has"]].drop(columns=["_has"])          # back to the quarters that exist

    # ---------------------------------------------------------------------
    # EBITDA IS NOT REBUILT AS revtq - xoprq WHERE oibdpq IS MISSING.
    #
    # That is Compustat's own construction of OIBDP, but it is not used, for two
    # independent reasons.
    #
    # 1. THE VENDOR SAYS THE INPUT DOES NOT EXIST FOR THE FIRMS WE NEED IT FOR.
    #    Compustat's definition of Operating Expense - Total (XOPR, XOPRQ) ends
    #    "This item is not available for banks", the same sentence that sits on
    #    OIBDP. So the back-door borrows an item that is undefined for exactly
    #    the issuers whose EBITDA is missing. That the column is nonetheless
    #    POPULATED for 84.6% of depository-bank firm-quarters does not make it
    #    usable: a value the vendor says is not available is not evidence.
    #
    # 2. THE RECOVERED NUMBERS DO NOT LOOK LIKE EBITDA. Measured on the 132,626
    #    firm-quarters the route would recover, the implied margin
    #    (revtq - xoprq) / revtq has a 1st percentile of -14.5 and a minimum of
    #    -22,699. Compustat's own published OIBDP does not behave that way. The
    #    rows Compustat declines to publish are declining for a reason.
    #
    # And it would not fill the gap it is aimed at. Of the 132,626 recovered
    # firm-quarters only 2,438, 1.8%, are depository banks; 94,701 are
    # non-financial firms.
    #
    # Operating leverage and Debt-to-EBITDA therefore use Compustat's annual EBITDA;
    # their quarterly comparison columns use Compustat's own quarterly oibdpq, not a rebuilt one. Where it is missing the bond-month leaves the
    # sample under KPP's complete-case rule, and that exclusion is documented
    # rather than patched.
    # ---------------------------------------------------------------------

    # row 23: F_q is formed on the MONTHLY grid below, from dlcq and dlttq carried separately,
    # so that a missing dlcq can take the annual dlc usable at the month.

    # One quarterly rule, RDQ else datadate + 4 months.
    q = q.sort_values(["gvkey", "qi"])
    _rdq = q["rdq"].where(q["rdq"] >= q["datadate"])          # a report date before the quarter end is a vendor error
    if QUARTERLY_TIMING == "gkx":
        _rdq = pd.Series(pd.NaT, index=_rdq.index)               # every quarter 4 months after its end (GKX)
    _avail = _rdq.fillna(q["datadate"] + pd.DateOffset(months=4))
    # The record attached at a date is the LATEST FISCAL QUARTER among those available, not
    # the one with the latest availability date: an older quarter whose report date is
    # missing (available at quarter end + 4 months) must not displace a newer quarter that
    # was reported earlier. Capping each quarter's availability at that of every later
    # quarter makes availability increase with the quarter, and the merge then takes the
    # newest available record (ties broken towards the later quarter).
    _cap = _avail.groupby(q["gvkey"]).transform(lambda s: s[::-1].cummin()[::-1])
    q["q_datadate"], q["q_avail"] = q["datadate"], _avail       # audit columns: the quarter's OWN availability
    q["avail_ep"] = _cap
    q["avail_tv"] = _cap
    got = _step(q.assign(avail=q["avail_ep"]), grid, ["ni_ttm"], QUARTERLY_MAX_AGE)
    link["ni_ttm"] = got["ni_ttm"]
    qcols = ["turn_vol", "turn_vol_cur4", "turn_vol_20q", "turn_vol_lagat", "dlcq", "dlttq", "fx_usd_q",
             "oibdpq", "saleq", "prof_q_nf", "prof_chg_q_nf", "oibdpq_ttm", "saleq_ttm", "prof_ttm_nf",
             "seqq", "ceqq", "pstkq", "pstkrq", "mibq",
             "cheq", "invtq", "atq", "ltq", "q_datadate", "q_avail"]
    got = _step(q.assign(avail=q["avail_tv"]), grid, qcols, QUARTERLY_MAX_AGE)
    for c in qcols:
        link[c] = got[c]
    # row 23 face value on the grid; link["dlc"] is the annual dlc usable at the month (datadate
    # + 6 months, held ANNUAL_MAX_AGE rows, same reporting currency as the quarterly items).
    link["F_q"], link["dlc_from_annual"] = _face_value_q(link["dlcq"], link["dlttq"],
                                                         link["dlc"], link["fx_usd_q"])
    _sub = link["dlc_from_annual"]
    print(f"  dlcq from the annual dlc (ruling P): {int(_sub.sum()):,} bond-months; "
          f"dlcq missing with dlttq and no usable annual dlc: "
          f"{int((link['dlcq'].isna() & link['dlttq'].notna() & link['dlc'].isna()).sum()):,}")
    print(f"  quarterly items attached: ni_ttm {100*link.ni_ttm.notna().mean():5.2f}%  "
          f"turn_vol {100*link.turn_vol.notna().mean():5.2f}%  "
          f"F_q {100*link.F_q.notna().mean():5.2f}%")

    # ---- the two EBITDA ratios. ANNUAL ITEM ONLY, see the block above ------
    # A zero or negative EBITDA gives no leverage reading (a loss-making issuer would rank as the
    # least levered), so both ratios are missing there, as the ratio is reported in practice.
    _e_ann = link["ebitda"].where(link["ebitda"] > 0)
    link["dte_annual"] = link["firm_debt_rc"] / _e_ann  # both in the reporting currency; the primary (annual)
    link["op_lev_ann"] = (link["revt"] - _e_ann) / _e_ann   # the primary (annual)
    # QUARTERLY DEBT. Where the quarter carries dlttq but no dlcq, the annual dlc
    # usable at the month stands in, as for row 23 (the Canadian quarterly extract has no dlcq column).
    link["debt_q_rc"], _subq = _debt_q(link["dlttq"], link["dlcq"], link["dlc"])
    print(f"  DLCQ: annual: dlcq from the annual dlc in the quarterly debt sum on {int(_subq.sum()):,} bond-months")
    _e_q = link["oibdpq"].where(link["oibdpq"] > 0)
    # rows 5 and 19 on one quarter's EBITDA: the comparison columns dte_q, op_lev_q (FREQ_ROWS below).
    link["dte"] = link["debt_q_rc"] / _e_q
    link["op_lev"] = (link["saleq"] - _e_q) / _e_q
    _e_ttm = link["oibdpq_ttm"].where(link["oibdpq_ttm"] > 0)           # comparison: four quarters
    link["dte_ttm"] = link["debt_q_rc"] / _e_ttm
    link["op_lev_ttm"] = (link["saleq_ttm"] - _e_ttm) / _e_ttm
    # row 11 quarterly version (DNR's DLTTQ + DLCQ), in USD; the primary is the annual firm_debt_ann and this value
    # becomes firm_debt_q in _apply_freq
    link["firm_debt_ann"] = link["firm_debt"]
    link["firm_debt"] = link["debt_q_rc"] * link["fx_usd_q"]
    # quarterly book equity, the annual rule's branches on the quarterly items
    # preferred stock in the quarterly rows 15 and 16 is the ANNUAL chain's value,
    # pstkrv, else pstkl, else pstk, else 0, from the annual record usable at the month (pstk_x),
    # as the annual dlc stands in for a missing dlcq; the quarterly file has no redemption or liquidating value. The pstkq version
    # is the comparison (bk_lev_pq, mkt_lev_pq).
    _pq = link["pstk_x"].fillna(0.0)
    link["pstk_q"] = _pq
    link["be_incl_q"] = link["seqq"].fillna(link["ceqq"] + _pq).fillna(link["atq"] - link["ltq"])
    link["be_excl_q"] = (link["seqq"] - _pq).fillna(link["ceqq"]).fillna(link["atq"] - link["ltq"] - _pq)
    # row 15 quarterly version (DNR's DLTTQ, DLCQ, MIBTQ, CHEQ; our quarterly file has mibq);
    # the comparison column bk_lev_q; the primary is bk_lev_ann
    link["bk_lev_ann"] = link["bk_lev"]
    link["bk_lev"] = ((link["be_incl_q"] + link["debt_q_rc"] + link["mibq"].fillna(0.0)
                       - link["cheq"] - link["invtq"].fillna(0.0)) / positive_be(link["be_excl_q"]))   # book equity <= 0: missing
    # rows 20 and 21, quarterly. Financial issuers have only the annual branch: our extracts have no quarterly total
    # expenses (xt) or bank costs (tcoe). One quarter's ratio for non-financial issuers beside the annual value of
    # financial issuers would put two scales in one ranked column, so prof and prof_chg are annual for every issuer;
    # prof_q_nf and prof_chg_q_nf are the quarterly non-financial comparison columns.
    link["prof_ann"], link["prof_chg_ann"] = link["prof"], link["prof_chg"]
    _nf = link["prof_branch"].eq("nonfin")                   # the quarterly comparison columns: non-financial only
    link["prof_q_nf"] = link["prof_q_nf"].where(_nf)
    link["prof_chg_q_nf"] = link["prof_chg_q_nf"].where(_nf)
    link["prof_ttm_nf"] = link["prof_ttm_nf"].where(_nf)
    print(f"  EBITDA ratios, quarterly versions (comparison columns since 17 Oct 2026): dte "
          f"{100*link.dte.notna().mean():5.2f}%   op_lev "
          f"{100*link.op_lev.notna().mean():5.2f}%")

    # --------------------------------------------------- the mixed ratios
    eq = pq.read_table(DATA / "equity_chars.parquet",
                       columns=["cusip", "date", "mcap", "sd_E", "mu_E"]).to_pandas()
    eq["date"] = pd.to_datetime(eq["date"]) + pd.offsets.MonthEnd(0)
    link = link.merge(eq, on=["cusip", "date"], how="left")
    mc = link["mcap"].replace(0, np.nan) / 1000.0        # CRSP thousands -> millions

    # row 4. KPP: "the sum of shareholders' equity and preferred stock divided
    # by equity market capitalization". SEQ already contains preferred stock,
    # so the literal reading double counts; no column is built for it.
    # NO DOUBLE COUNT. be_incl is already book equity INCLUDING preferred,
    # reached by the branch in be_incl_pstk. Adding pstk here would be the
    # double count and it is gone.
    # Every Compustat amount that meets the US-dollar market cap is
    # converted at the rate of its own fiscal period end (fx_usd, fx_usd_q; 1 for
    # US-dollar firms). The pure Compustat ratios above are not converted.
    _fx = link["fx_usd"]
    link["bp"] = (positive_be(link["be_incl"]) * _fx) / mc      # missing where its book equity is <= 0
    link["ep"] = (link["ni_ttm"] * link["fx_usd_q"]) / mc
    link["mkt_lev_ann"] = ((mc + (link["firm_debt_rc"] + link["mib"].fillna(0.0)
                                  + link["pstk_x"] - link["che"] - link["invt"].fillna(0.0)) * _fx)
                           / mc)                     # the primary (annual)
    # row 16 quarterly version (as DNR), converted at the quarter end's rate; the comparison column
    # mkt_lev_q
    link["mkt_lev"] = ((mc + (link["debt_q_rc"] + link["mibq"].fillna(0.0) + link["pstk_q"]
                              - link["cheq"] - link["invtq"].fillna(0.0)) * link["fx_usd_q"]) / mc)
    # The five rows of FREQ_ROWS take their annual columns; the quarterly values
    # computed above are kept as <col>_q. Nothing after this line reads these five columns.
    link = _apply_freq(link)
    print(f"  FREQ: {ACCOUNTING_FREQ}: rows 5, 11, 15, 16, 19 from "
          f"{'the annual' if ACCOUNTING_FREQ == 'annual' else 'the quarterly'} items; quarterly kept as <col>_q")
    # COMPARISON: preferred = pstkq, else 0
    _pqq = link["pstkq"].fillna(0.0)
    _biq = link["seqq"].fillna(link["ceqq"] + _pqq).fillna(link["atq"] - link["ltq"])
    _beq = (link["seqq"] - _pqq).fillna(link["ceqq"]).fillna(link["atq"] - link["ltq"] - _pqq)
    link["bk_lev_pq"] = ((_biq + link["debt_q_rc"] + link["mibq"].fillna(0.0) - link["cheq"]
                          - link["invtq"].fillna(0.0)) / positive_be(_beq))   # book equity <= 0: missing
    link["mkt_lev_pq"] = ((mc + (link["debt_q_rc"] + link["mibq"].fillna(0.0) + _pqq
                                 - link["cheq"] - link["invtq"].fillna(0.0)) * link["fx_usd_q"]) / mc)
    # COMPARISON: preferred = pstkrq, else pstkq, else 0
    _prq = link["pstkrq"].fillna(link["pstkq"]).fillna(0.0)
    _bi = link["seqq"].fillna(link["ceqq"] + _prq).fillna(link["atq"] - link["ltq"])
    _be = (link["seqq"] - _prq).fillna(link["ceqq"]).fillna(link["atq"] - link["ltq"] - _prq)
    link["bk_lev_prq"] = ((_bi + link["debt_q_rc"] + link["mibq"].fillna(0.0) - link["cheq"]
                           - link["invtq"].fillna(0.0)) / positive_be(_be))   # book equity <= 0: missing
    link["mkt_lev_prq"] = ((mc + (link["debt_q_rc"] + link["mibq"].fillna(0.0) + _prq
                                  - link["cheq"] - link["invtq"].fillna(0.0)) * link["fx_usd_q"]) / mc)

    # row 23. Bharath and Shumway (2008), equations 8 to 13, the naive predictor.
    # F = dlc + 0.5 dltt, Bharath and Shumway (2008) verbatim: "we take F, the
    # face value of debt, to be debt in current liabilities (COMPUSTAT data item
    # 45) plus one half of long term debt (COMPUSTAT data item 51)". Items 45
    # and 51 are DLC and DLTT. They read them from the QUARTERLY file, so the
    # quarterly pair is primary here and the annual pair is the fallback and the
    # comparison run. Within the quarterly leg a missing dlcq takes the annual dlc
    # (F_q above).
    F_ann = _debt_sum(link["dlc"], 0.5 * link["dltt"]) * _fx
    # a quarterly debt of exactly zero (a firm with no short-term debt and no long-term debt in the
    # quarterly file) falls back to the annual leg, as a missing quarterly debt does
    F = link["F_q"].where(link["F_q"] > 0.0).fillna(F_ann)
    # A firm with no debt has no default point; ln((E+F)/F) is
    # infinite and the built column carried +inf on 1,188 bond-months. Bharath
    # and Shumway define the naive predictor for a firm with a face value of
    # debt; with F = 0 the quantity is undefined, so it is missing, not
    # infinite (tests/test_characteristic_formulas.py::test_zero_debt).
    F = F.where(F > 0.0)
    F_ann = F_ann.where(F_ann > 0.0)
    link["d2d_F"] = F                                   # audit column: the F row 23 uses
    E = mc
    sd_E = link["sd_E"]
    sd_D = 0.05 + 0.25 * sd_E
    sd_V = (E / (E + F)) * sd_E + (F / (E + F)) * sd_D
    link["d2d"] = ((np.log((E + F) / F) + (link["mu_E"] - 0.5 * sd_V ** 2))
                   / sd_V)
    # PD = N(-DD). Computed with the COMPLEMENTARY error function, not with
    # 0.5*(1 + erf(-DD/sqrt(2))). That form catastrophically cancels: once
    # erf(DD/sqrt(2)) rounds to 1.0, which happens at DD of about 8.5 in double
    # precision, the expression returns exactly 0. Measured on the 15 Sep build
    # it returned a hard zero for 600,441 of 1,499,586 linked bond-months, 40%,
    # and that is what made the upper tail of pd_merton look impossibly thin.
    # 0.5*erfc(DD/sqrt(2)) is the same quantity with no subtraction, and stays
    # accurate down to about 1e-308, i.e. DD of about 37.5.
    from math import erfc
    # RENAMED. It was pd_merton, which was wrong: this is not the
    # structural Merton probability, it is Bharath and Shumway's NAIVE predictor,
    # equation 13, pi_naive = N(-Naive DD).
    link["pd_naive"] = 0.5 * np.vectorize(erfc)(link["d2d"] / np.sqrt(2.0))
    link["d2d_annual_debt"] = ((np.log((E + F_ann) / F_ann)
                                + (link["mu_E"] - 0.5 * sd_V ** 2)) / sd_V)

    assert len(link) == n0, "row count changed"
    assert link.duplicated(["cusip", "date"]).sum() == 0, "duplicate bond-months"

    cols = ["cusip", "date", "gvkey", "bp", "dte", "ep",
            "firm_debt", "bk_lev", "mkt_lev", "turn_vol", "op_lev", "prof",
            "prof_lagat", "prof_chg", "prof_branch", "prof_sic_hdr",
            "d2d", "pd_naive",
            "d2d_annual_debt", "turn_vol_lagat", "curcd", "fx_usd", "dlc_from_annual",
            "turn_vol_20q", "dte_annual", "op_lev_ann", "firm_debt_ann", "bk_lev_ann", "mkt_lev_ann",
            "prof_ann", "prof_chg_ann", "prof_q_nf", "prof_chg_q_nf",
            "dte_ttm", "op_lev_ttm", "prof_ttm_nf", "bk_lev_prq", "mkt_lev_prq", "bk_lev_pq", "mkt_lev_pq",
            "turn_vol_cur4", "dte_q", "firm_debt_q", "bk_lev_q", "mkt_lev_q", "op_lev_q",
            "a_datadate", "a_avail", "q_datadate", "q_avail", "d2d_F",
            "be_incl", "be_excl", "be_excl_q"]      # audit columns for the book-equity test
    _nu = link["curcd"].notna() & link["curcd"].ne("USD")
    print(f"\nbond-months whose accounts are in a currency other than USD (D1): {int(_nu.sum()):,}")
    out = link[cols]
    print("\ncoverage as a share of ALL bond-months:")
    for c in cols[3:]:
        if out[c].dtype == object or out[c].dtype == bool:
            continue
        print(f"  {c:<14}{100*out[c].notna().mean():6.2f}%")
    print("\nlevels, median and interquartile range:")
    num = [c for c in cols[3:] if out[c].dtype != object and out[c].dtype != bool
           and not pd.api.types.is_datetime64_any_dtype(out[c])]      # the audit dates are not summarised
    print(out[num].describe().T[["25%", "50%", "75%"]].round(4).to_string())
    print("\nProfitability branch mix, bond-months:")
    print((100 * out["prof_branch"].value_counts(normalize=True, dropna=False))
          .round(2).to_string())

    _out = DATA / "_build/accounting_chars_smoke.parquet" if os.environ.get("ACCT_SMOKE") else OUT
    if os.environ.get("ACCT_SMOKE") and os.environ.get("ACCT_QTIMING"):
        _out = DATA / f"_build/accounting_chars_smoke_{QUARTERLY_TIMING}.parquet"
    out.to_parquet(_out, index=False, compression="zstd")
    print(f"\nwrote {_out}  rows {len(out):,}")


if __name__ == "__main__":
    main()
