"""
Three build-integrity tests that no unit test could have caught.

  1. DISTANCE TO DEFAULT, HAND COMPUTED for three named bond-months. The four
     raw inputs are written out here as constants read off the Compustat and
     CRSP rows, the Bharath and Shumway chain is recomputed in this file, and
     the built column must reproduce it. This is the only test that checks the
     FORMULA rather than the plumbing.
  2. UNITS, per characteristic. Each built column's median must sit inside a
     stated band. This is the class of test that would have caught the CRSP
     thousands error, where a column was right to a factor of 1,000.
  3. LINK SOURCE CONSISTENCY. The bond-firm link is layered, five sources
     applied in order, and nothing verified that a later source never
     contradicts an earlier one.

All three read the built parquets, so they are marked integration.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DATA = ROOT / "data"

pytestmark = pytest.mark.integration


def _need(name: str) -> Path:
    p = DATA / name
    if not p.exists():
        pytest.skip(f"{name} not built")
    return p


# ---------------------------------------------------------------------------
# 1. Distance to default, hand computed
# ---------------------------------------------------------------------------
# Each case is a real bond-month at 2015-06-30, with the inputs read off the
# source rows: dlcq and dlttq from the most recent Compustat quarter whose rdq
# had passed, and MthCap, sd_E and mu_E from the built equity file. The
# expected DD is what a person gets with a calculator, not what the pipeline
# printed: the arithmetic below is an independent implementation.
#
#   701081AX9  gvkey  8357  2015Q1: dlcq 0.000, dlttq   585.000   a levered issuer
#   080555AE5  gvkey  4988  2015Q1: dlcq 7.854, dlttq 4,351.548   investment grade
#   237194AE5  gvkey 31846  2015Q2: dlcq 18.600, dlttq 1,578.500  very safe
D2D_CASES = [
    ("701081AX9", 0.0,    585.000,   405986.20, 0.573917, -0.490797),
    ("080555AE5", 7.854,  4351.548, 7275271.92, 0.254162,  0.282146),
    ("237194AE5", 18.600, 1578.500, 8941295.36, 0.205994,  0.599232),
]
D2D_DATE = "2015-06-30"


def _hand_d2d(dlcq: float, dlttq: float, mcap_thousands: float,
              sd_E: float, mu: float) -> tuple[float, float]:
    """
    Bharath and Shumway (2008), equations 8 to 13, worked by hand.

      F        = dlc + 0.5 dltt          (their eq 8, "debt in current
                 liabilities plus one half of long term debt")
      E        = market cap in MILLIONS  (Compustat units; CRSP ships thousands)
      sd_D     = 0.05 + 0.25 sd_E        (eq 9)
      sd_V     = E/(E+F) sd_E + F/(E+F) sd_D                       (eq 10)
      mu       = the firm's own return over the past year          (eq 11)
      DD       = [ln((E+F)/F) + (mu - 0.5 sd_V^2) T] / (sd_V sqrt T), T = 1
      PD       = N(-DD)                                            (eq 13)
    """
    F = dlcq + 0.5 * dlttq
    E = mcap_thousands / 1000.0
    sd_D = 0.05 + 0.25 * sd_E
    sd_V = (E / (E + F)) * sd_E + (F / (E + F)) * sd_D
    dd = (math.log((E + F) / F) + (mu - 0.5 * sd_V ** 2)) / sd_V
    pd_ = 0.5 * math.erfc(dd / math.sqrt(2.0))
    return dd, pd_


@pytest.fixture(scope="module")
def acc() -> pd.DataFrame:
    d = pd.read_parquet(_need("accounting_chars.parquet"))
    d["date"] = pd.to_datetime(d["date"])
    d["cusip"] = d["cusip"].astype("string").str.strip().str.upper()
    return d


class TestDistanceToDefaultAgainstHandCalculation:

    @pytest.mark.parametrize("case", D2D_CASES, ids=[c[0] for c in D2D_CASES])
    def test_built_column_reproduces_the_hand_calculation(self, acc, case):
        cusip, dlcq, dlttq, mcap, sd_E, mu = case
        row = acc[(acc.cusip == cusip) & (acc.date == D2D_DATE)]
        if row.empty:
            pytest.skip(f"{cusip} has no row at {D2D_DATE} in this build")
        dd_hand, _ = _hand_d2d(dlcq, dlttq, mcap, sd_E, mu)
        dd_built = float(row["d2d"].iloc[0])
        # The inputs above are rounded to six decimals, which is worth about
        # 1e-4 on the largest DD; nothing looser than that is acceptable.
        assert dd_built == pytest.approx(dd_hand, abs=1e-3), (
            f"{cusip}: built DD {dd_built:.6f} against hand {dd_hand:.6f}")

    @pytest.mark.parametrize("case", D2D_CASES, ids=[c[0] for c in D2D_CASES])
    def test_probability_is_the_complementary_error_function(self, acc, case):
        """
        Regression guard for the 15 Sep defect: PD was computed as
        0.5(1 + erf(-DD/sqrt2)), which cancels to EXACTLY ZERO once DD passes
        about 8.5, and did so on 600,441 of 1,499,586 firm-months. The third
        case has DD above 15, so it is the one that would fail.
        """
        cusip, dlcq, dlttq, mcap, sd_E, mu = case
        row = acc[(acc.cusip == cusip) & (acc.date == D2D_DATE)]
        if row.empty:
            pytest.skip(f"{cusip} has no row at {D2D_DATE} in this build")
        _, pd_hand = _hand_d2d(dlcq, dlttq, mcap, sd_E, mu)
        pd_built = float(row["pd_naive"].iloc[0])
        assert pd_built > 0.0, "PD underflowed to exactly zero"
        assert pd_built == pytest.approx(pd_hand, rel=1e-3)

    def test_probability_is_monotone_in_distance_to_default(self, acc):
        d = acc.dropna(subset=["d2d", "pd_naive"]).sample(
            n=20_000, random_state=0)
        r = d[["d2d", "pd_naive"]].corr(method="spearman").iloc[0, 1]
        assert r < -0.999, f"PD should be strictly decreasing in DD, got {r:.4f}"


# ---------------------------------------------------------------------------
# 2. Units
# ---------------------------------------------------------------------------
# (file, column, low, high, what the band means). The bands are wide: they are
# there to catch a factor of 100 or 1,000, not to pin a number. A band that is
# tight enough to fail on a real data update is worse than no band at all.
UNIT_BANDS = [
    ("accounting_chars.parquet", "bp",        0.05,   3.0,   "book to price, a ratio near 0.5"),
    ("accounting_chars.parquet", "ep",        0.005,  0.30,  "earnings yield, a few per cent"),
    ("accounting_chars.parquet", "dte",       0.5,    20.0,  "debt to EBITDA, low single digits"),
    ("accounting_chars.parquet", "bk_lev",    0.5,    10.0,  "book leverage, above one"),
    ("accounting_chars.parquet", "mkt_lev",   0.5,    10.0,  "market leverage, above one"),
    ("accounting_chars.parquet", "prof",      0.01,   1.0,   "gross profits over assets"),
    ("accounting_chars.parquet", "turn_vol",  1e-4,   0.5,   "sd of quarterly sales over assets"),
    ("accounting_chars.parquet", "d2d",       0.5,    30.0,  "standard deviations from default"),
    ("accounting_chars.parquet", "firm_debt", 100.0,  1e6,   "MILLIONS of dollars, Compustat units"),
    ("equity_chars.parquet",     "mcap",      1e5,    1e9,   "THOUSANDS of dollars, CRSP units"),
    ("equity_chars.parquet",     "eq_vol",    0.05,   1.5,   "annualised equity volatility"),
    ("equity_chars.parquet",     "sd_E",      0.05,   1.5,   "annualised equity volatility"),
    ("equity_chars.parquet",     "mom6_eq",  -0.5,    0.5,   "a five-month equity return"),
    ("oas_chars.parquet",        "oas",       0.001,  0.10,  "DECIMAL spread, not basis points"),
    ("oas_chars.parquet",        "spread_dur", 1.0,   15.0,  "years"),
    ("fisd_chars.parquet",       "coupon",    1.0,    12.0,  "PER CENT, not decimal"),
    ("fisd_chars.parquet",       "rating",    1.0,    22.0,  "the 22-notch S&P scale"),
    ("monthly_window_chars.parquet", "bond_vol_m", 0.002, 0.20, "monthly bond return sd"),
    ("monthly_window_chars.parquet", "var_m",  -0.50,  0.0,   "a loss, so negative"),
    ("vix_beta.parquet",         "vix_beta", -1.0,    1.0,   "a regression coefficient"),
    ("derived_spread_chars.parquet", "mom6_spread", -1.0, 1.0, "a log spread change"),
]


@pytest.mark.parametrize("fname,col,lo,hi,why",
                         UNIT_BANDS,
                         ids=[f"{f.split('_')[0]}:{c}" for f, c, *_ in UNIT_BANDS])
def test_column_median_is_on_the_right_scale(fname, col, lo, hi, why):
    d = pd.read_parquet(_need(fname), columns=[col])
    med = float(d[col].median())
    assert lo <= med <= hi, (
        f"{fname}:{col} median {med:.6g} is outside [{lo:g}, {hi:g}]. "
        f"Expected {why}. A median off by a factor of 100 or 1,000 is a units "
        f"error, and a rank-standardised model will not tell you about it.")


# ---------------------------------------------------------------------------
# 3. Link source consistency
# ---------------------------------------------------------------------------
class TestLinkSources:

    @pytest.fixture(scope="class")
    @classmethod
    def link(cls) -> pd.DataFrame:
        d = pd.read_parquet(_need("bond_firm_link.parquet"))
        d["date"] = pd.to_datetime(d["date"])
        return d

    def test_unique_on_bond_month(self, link):
        assert not link.duplicated(["cusip", "date"]).any()

    def test_every_linked_row_names_its_source(self, link):
        linked = link["permno"].notna() | link["gvkey"].notna()
        named = link["source"].astype("string").str.len().fillna(0) > 0
        assert (linked & ~named).sum() == 0, (
            f"{int((linked & ~named).sum()):,} rows carry an identifier but no "
            "source, so the layering cannot be audited")

    def test_no_source_contradicts_another_on_the_same_bond(self, link):
        """
        The layered link applies five sources in order and a later one must
        never overwrite an earlier one. The observable consequence is that a
        single bond must not be assigned two different permnos on the same day
        by two different sources; across time a bond CAN change permno, because
        issuers merge, so the test is within (cusip, date).
        """
        d = link.dropna(subset=["permno"])
        n = d.groupby(["cusip", "date"])["permno"].nunique()
        assert int((n > 1).sum()) == 0, (
            f"{int((n > 1).sum()):,} bond-months carry more than one permno")

    def test_a_bond_keeps_one_gvkey_for_most_of_its_life(self, link):
        """
        A bond changing gvkey every few months is the signature of a bad match,
        not of corporate action. Allow changes, but not many.
        """
        d = link.dropna(subset=["gvkey"]).sort_values(["cusip", "date"])
        chg = d.groupby("cusip")["gvkey"].apply(lambda s: (s != s.shift()).sum() - 1)
        share = float((chg > 2).mean())
        assert share < 0.01, (
            f"{100 * share:.2f}% of bonds change gvkey more than twice")

    # ------------------------------------------------------------------
    # permco. The link is matched through companies; keeping the company
    # as well as the security makes a share-class slip (right company,
    # wrong permno) visible.
    # ------------------------------------------------------------------
    def test_link_carries_permco(self, link):
        assert "permco" in link.columns, (
            "bond_firm_link.parquet has no permco column: rebuild it with "
            "python3 reference_pipeline/build_bond_firm_link.py")
        has = link["permno"].notna()
        share = float(link.loc[has, "permco"].notna().mean())
        # Measured: 91.67%. The remainder are bond-months whose
        # permno has no CRSP monthly row in that month, i.e. the equity was
        # not live although the link names it; that gap is reported, not hidden.
        assert share > 0.90, (
            f"permco present for only {100 * share:.2f}% of linked rows")

    def test_permno_belongs_to_its_permco_in_crsp_header(self, link):
        """
        Independent source: the CRSP header file names one permco per permno.
        Every (permno, permco) pair in the link must agree with it, up to the
        rare corporate restructurings where CRSP itself moves a permno between
        permcos over time.
        """
        assert "permco" in link.columns, "rebuild the link first"
        h = pd.read_csv(DATA / "CRSP Stock Header Information.csv",
                        usecols=["PERMNO", "PERMCO"]).drop_duplicates("PERMNO")
        d = link.dropna(subset=["permno", "permco"]).copy()
        d["permno"] = d["permno"].astype("int64")
        m = d.merge(h, left_on="permno", right_on="PERMNO", how="left")
        known = m["PERMCO"].notna()
        agree = float((m.loc[known, "permco"].astype("int64")
                       == m.loc[known, "PERMCO"].astype("int64")).mean())
        assert agree > 0.995, (
            f"link permco disagrees with the CRSP header permco on "
            f"{100 * (1 - agree):.2f}% of linked bond-months")

    def test_wrds_permco_route_kept_the_company_it_was_matched_through(self, link):
        """
        Rows sourced 'wrds_permco' were filled by taking the primary security
        of the permco named in Bond_CRSP_Link. The carried permco must be that
        permco, or the route silently changed company.
        """
        assert "permco" in link.columns, "rebuild the link first"
        d = link[link["source"].astype(str) == "wrds_permco"].dropna(subset=["permco"])
        if d.empty:
            pytest.skip("no wrds_permco rows in this link build")
        b = pd.read_csv(DATA / "Bond_CRSP_Link.csv", dtype={"CUSIP": str})
        b["CUSIP"] = b["CUSIP"].str.upper()
        for c in ("link_startdt", "link_enddt"):
            b[c] = pd.to_datetime(b[c], errors="coerce")
        d = d.assign(cusip=d["cusip"].astype(str).str.upper(),
                     date=pd.to_datetime(d["date"]))
        m = d.merge(b[["CUSIP", "PERMCO", "link_startdt", "link_enddt"]],
                    left_on="cusip", right_on="CUSIP", how="inner")
        m = m[(m["date"] >= m["link_startdt"].fillna(pd.Timestamp("1900-01-01")))
              & (m["date"] <= m["link_enddt"].fillna(pd.Timestamp("2099-12-31")))]
        m = m.drop_duplicates(["cusip", "date"])
        agree = float((m["permco"].astype("int64") == m["PERMCO"].astype("int64")).mean())
        assert agree > 0.99, (
            f"wrds_permco rows carry a different permco from the WRDS link on "
            f"{100 * (1 - agree):.2f}% of rows")


class TestCrspExtractCoversTheLink:
    """
    The CRSP permno list was built from the
    US-only panel; link steps added later (Bond_CRSP_Link,
    the CCM reverse route, the issuer-name route) named permnos that were never
    pulled. Nothing checked that every permno the US link names has CRSP rows.
    The allowance below is the MEASURED gap; it goes to zero once the pull in
    docs/data_linkage_state.md is made and the extract files are on disk.
    """
    EXPECTED_MISSING_WINDOW_PERMNOS = 1   # measured after the extra_288 pull; the one is on 22 window bond-months
    WINDOW = (pd.Timestamp("2003-08-31"), pd.Timestamp("2020-09-30"))

    @staticmethod
    def _monthly_files():
        return [DATA / "CRSP Quarterly Update Stock - Version 2 Monthly Stock File .csv"] + \
               sorted(DATA.glob("*Monthly Stock File*extra*.csv"))

    def test_every_permno_named_by_the_link_in_the_window_has_crsp_rows(self):
        """All countries of domicile. Before the
        extra_288 pull the non-US bond-months lacked CRSP rows for 269 permnos."""
        link = pd.read_parquet(DATA / "bond_firm_link.parquet", columns=["cusip", "date", "permno"])
        link["date"] = pd.to_datetime(link["date"]) + pd.offsets.MonthEnd(0)
        link = link[link["permno"].notna() & link["date"].between(*self.WINDOW)]
        named = set(link["permno"].astype(int))
        have = set()
        for f in self._monthly_files():
            have |= set(pd.read_csv(f, usecols=["PERMNO"])["PERMNO"].astype(int))
        missing = sorted(named - have)
        assert len(missing) <= self.EXPECTED_MISSING_WINDOW_PERMNOS, (
            f"{len(missing)} permnos named by the link on window bond-months have no CRSP monthly rows on "
            f"disk (recorded allowance {self.EXPECTED_MISSING_WINDOW_PERMNOS}); the link grew and the "
            f"extract did not. First ten: {missing[:10]}")

    def test_extra_crsp_files_agree_with_header_and_with_each_other(self):
        """The '*extra*' CRSP files are read by the same globs as the main extract, so
        their columns, company codes and returns must be consistent with the rest of
        CRSP on disk: (a) every PERMCO equals the CRSP header PERMCO for that permno;
        (b) every monthly row lies inside the header's security span; (c) compounding
        the daily returns of a month reproduces the monthly return on at least 99% of
        permno-months with 15 or more daily returns (the rest are months with a
        delisting or a missing daily print). Written for the extra_288 pull."""
        hdr = pd.read_csv(DATA / "CRSP Stock Header Information.csv",
                          usecols=["PERMNO", "PERMCO", "SecurityBegDt", "SecurityEndDt"])
        for mf in sorted(DATA.glob("*Monthly Stock File*extra*.csv")):
            m = pd.read_csv(mf, usecols=["PERMNO", "PERMCO", "MthCalDt", "MthRet"]).drop_duplicates(["PERMNO", "MthCalDt"])
            mm = m.merge(hdr, on="PERMNO", how="left", suffixes=("", "_hdr"))
            assert mm["PERMCO_hdr"].notna().all(), f"{mf.name}: permnos absent from the CRSP header"
            assert (mm["PERMCO"] == mm["PERMCO_hdr"]).all(), f"{mf.name}: PERMCO disagrees with the header"
            dt = pd.to_datetime(mm["MthCalDt"])
            slack = pd.Timedelta(days=31)
            inside = (dt >= pd.to_datetime(mm["SecurityBegDt"]) - slack) & (dt <= pd.to_datetime(mm["SecurityEndDt"]) + slack)
            assert inside.all(), f"{mf.name}: {int((~inside).sum())} rows outside the header security span"
            df_ = DATA / mf.name.replace("Monthly", "Daily")
            if not df_.exists():
                continue
            d = pd.read_csv(df_, usecols=["PERMNO", "DlyCalDt", "DlyRet"]).drop_duplicates(["PERMNO", "DlyCalDt"])
            d["DlyRet"] = pd.to_numeric(d["DlyRet"], errors="coerce")
            d = d.dropna(subset=["DlyRet"])
            d["mo"] = pd.to_datetime(d["DlyCalDt"]).dt.to_period("M")
            g = d.groupby(["PERMNO", "mo"])["DlyRet"]
            comp = pd.DataFrame({"comp": g.apply(lambda s: float(np.prod(1.0 + s.to_numpy()) - 1.0)), "n": g.size()}).reset_index()
            m["mo"] = pd.to_datetime(m["MthCalDt"]).dt.to_period("M")
            m["MthRet"] = pd.to_numeric(m["MthRet"], errors="coerce")
            j = comp.merge(m[["PERMNO", "mo", "MthRet"]], on=["PERMNO", "mo"]).dropna(subset=["MthRet"])
            j = j[j["n"] >= 15]
            assert len(j) > 1000, f"{mf.name}: too few permno-months to compare ({len(j)})"
            share = float(((j["comp"] - j["MthRet"]).abs() < 1e-4).mean())
            assert share >= 0.99, f"{mf.name}: daily returns compound to the monthly return on only {share:.4f} of permno-months"


class TestLinkV2FourChecks:
    """
    Four checks that run with every commit so that known link errors
    cannot come back unnoticed. The link is version 2
    (build_bond_firm_link.py: OSBAP's 2026 linker first, documented
    overrides, the issuer's own security by CUSIP6, the listing guard, gvkey from CCM).
    """
    WINDOW = (pd.Timestamp("2003-08-31"), pd.Timestamp("2020-09-30"))

    @pytest.fixture(scope="class")
    @classmethod
    def win(cls) -> pd.DataFrame:
        d = pd.read_parquet(_need("bond_firm_link.parquet"))
        d["date"] = pd.to_datetime(d["date"]) + pd.offsets.MonthEnd(0)
        return d[d["date"].between(*cls.WINDOW)].reset_index(drop=True)

    @pytest.fixture(scope="class")
    @classmethod
    def header(cls) -> pd.DataFrame:
        h = pd.read_csv(DATA / "CRSP Stock Header Information.csv",
                        usecols=["PERMNO", "PERMCO", "SecurityBegDt", "SecurityEndDt", "SecurityNm"]).drop_duplicates("PERMNO")
        h["b"] = pd.to_datetime(h["SecurityBegDt"]).dt.to_period("M")
        h["e"] = pd.to_datetime(h["SecurityEndDt"]).dt.to_period("M")
        return h.set_index("PERMNO")

    @pytest.fixture(scope="class")
    @classmethod
    def crsp_months(cls) -> set:
        keys = set()
        for f in [DATA / "CRSP Quarterly Update Stock - Version 2 Monthly Stock File .csv"] + \
                 sorted(DATA.glob("*Monthly Stock File*extra*.csv")):
            m = pd.read_csv(f, usecols=["PERMNO", "MthCalDt"])
            per = pd.to_datetime(m["MthCalDt"]).dt.to_period("M").astype("int64")
            keys |= set(zip(m["PERMNO"].astype("int64"), per))
        return keys

    def test_1_every_window_bond_month_with_a_permno_has_a_crsp_row_unless_last_month(self, win, header, crsp_months):
        d = win[win["permno"].notna()].copy()
        d["pn"] = d["permno"].astype("int64")
        d["per"] = d["date"].dt.to_period("M")
        last = d["pn"].map(header["e"])
        d = d[d["per"] != last]                     # a security that delists inside the month has no month-end row
        keys = list(zip(d["pn"], d["per"].astype("int64")))
        missing = [k for k in keys if k not in crsp_months]
        assert len(missing) == 0, (
            f"{len(missing):,} window bond-months name a permno with no CRSP monthly row that month "
            f"(allowance 0; pull the permnos in data/_build/link_review/permnos_without_crsp_rows.csv). "
            f"First: {missing[:5]}")

    def test_2_extra_crsp_files_lie_inside_the_header_listing_by_whole_months(self, header):
        for mf in sorted(DATA.glob("*Monthly Stock File*extra*.csv")):
            m = pd.read_csv(mf, usecols=["PERMNO", "MthCalDt"]).drop_duplicates()
            per = pd.to_datetime(m["MthCalDt"]).dt.to_period("M")
            b = m["PERMNO"].map(header["b"]); e = m["PERMNO"].map(header["e"])
            known = b.notna()
            bad = int(((per < b) | (per > e))[known].sum())
            assert bad == 0, f"{mf.name}: {bad:,} rows outside the header's listing (by month)"

    def test_3_no_permno_outside_its_listing_or_absent_from_the_header(self, win, header):
        d = win[win["permno"].notna()].copy()
        d["pn"] = d["permno"].astype("int64")
        d["per"] = d["date"].dt.to_period("M")
        inhdr = d["pn"].isin(header.index)
        assert int((~inhdr).sum()) == 0, f"{int((~inhdr).sum()):,} window bond-months carry a permno not in the CRSP header"
        b = d["pn"].map(header["b"]); e = d["pn"].map(header["e"])
        out = int(((d["per"] < b) | (d["per"] > e)).sum())
        assert out == 0, f"{out:,} window bond-months carry a permno outside its CRSP listing (whole months)"

    def test_4_gvkey_is_ccm_gvkey_for_the_permno_where_ccm_links_it(self, win):
        cc = pd.read_csv(DATA / "CRSP:Compustat Merged - Fundamentals Annual(vol3).csv",
                         usecols=["GVKEY", "LINKPRIM", "LINKTYPE", "LPERMNO", "LINKDT", "LINKENDDT"])
        cc = cc[cc["LINKTYPE"].isin(["LC", "LU"]) & cc["LINKPRIM"].isin(["P", "C"])].dropna(subset=["LPERMNO"])
        cc["lo"] = pd.to_datetime(cc["LINKDT"], errors="coerce").fillna(pd.Timestamp("1900-01-01")).dt.to_period("M")
        cc["hi"] = pd.to_datetime(cc["LINKENDDT"], errors="coerce").fillna(pd.Timestamp("2099-12-31")).dt.to_period("M")
        cc = cc.groupby(["LPERMNO", "GVKEY"], as_index=False).agg(lo=("lo", "min"), hi=("hi", "max"))
        cc["LPERMNO"] = cc["LPERMNO"].astype("int64")
        d = win[win["permno"].notna()].sample(n=min(200_000, int(win["permno"].notna().sum())), random_state=0).copy()
        d["pn"] = d["permno"].astype("int64")
        d["per"] = d["date"].dt.to_period("M")
        m = d.reset_index().merge(cc, left_on="pn", right_on="LPERMNO", how="inner")
        m = m[(m["per"] >= m["lo"]) & (m["per"] <= m["hi"])]
        cands = m.groupby("index")["GVKEY"].agg(set)
        dd = d.loc[cands.index]
        ok = [(pd.notna(g) and int(g) in c) for g, c in zip(dd["gvkey"], cands)]
        bad = int(len(ok) - sum(ok))
        assert bad == 0, f"{bad:,} of {len(ok):,} sampled window bond-months carry a gvkey that is not CCM's for their permno"

    def test_issuer_listed_implies_a_permno(self, win):
        """The issuer's own security is listed that month, so a permno must be chosen (step 2)."""
        n = int((win["own_listed"] & win["permno"].isna()).sum())
        assert n == 0, f"{n:,} window bond-months have a listed issuer and no permno"

    def test_5_every_listed_share_class_of_a_linked_company_has_crsp_rows(self, win, header, crsp_months):
        """The firm's market capitalisation is the sum over the company's share classes, so every
        security of a linked PERMCO that is listed in a linked month must have a CRSP monthly row;
        a class missing from the extracts would understate the firm's market cap silently."""
        d = win.loc[win["permco"].notna(), ["permco", "date"]].drop_duplicates()
        d["m"] = d["date"].dt.to_period("M")
        h = header.reset_index()[["PERMNO", "PERMCO", "b", "e", "SecurityNm"]]
        h = h[h["SecurityNm"].astype(str).str.contains("; COM", regex=False)]     # common equity classes only
        x = d.merge(h, left_on="permco", right_on="PERMCO", how="inner")
        x = x[(x["m"] >= x["b"]) & (x["m"] <= x["e"])]
        keys = list(zip(x["PERMNO"].astype("int64"), x["m"].astype("int64")))
        missing = x.loc[[k not in crsp_months for k in keys]]
        # the last listed month of a security has no row when it delists before the month end
        missing = missing[missing["m"] < missing["e"]]
        bad = sorted(missing["PERMNO"].unique().tolist())
        assert not bad, (f"{len(bad)} share classes of linked companies have listed months without a CRSP row "
                         f"({len(missing):,} class-months): permnos {bad[:20]}; pull them as another "
                         f"'Monthly Stock File(extra_*).csv'")
