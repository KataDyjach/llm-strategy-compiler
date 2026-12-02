"""Book equity at or below zero gives a missing ratio, and the Profitability of financial firms is tested.

One test for every place with the same property: every ratio whose denominator is book equity.
  Oracle 1, reference_pipeline/build_accounting_chars.py: Book leverage (row 15; annual primary bk_lev, quarterly
    comparison bk_lev_q, preferred-stock comparisons bk_lev_pq and bk_lev_prq), the financial branches of Profitability
    (row 20, prof, and so Profitability change, row 21, prof_chg), Book-to-price (row 4, bp, over its own book equity
    including preferred stock);
  Oracle 2, reference_pipeline/build_jkp_firm_chars.py: be_x <= 0 set missing (JKP's accounting_chars.sas lines 240-244)
    before jf_bk_lev = at_x / be_x and jf_bp = be_x / me;
  the audit recomputation, tools/audit_2026_10_06_accounting.py (rows 4, 15, 20, 21).
The source test checks the code of all three; the data tests check the built files (they need a build that
writes the audit columns be_incl, be_excl and be_excl_q); the bank and other-financial branches of row 20 are
recomputed from the raw CCM files by the audit's own code (no builder function is imported).
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REQUIRE = os.environ.get("REQUIRE_BUILT_DATA") == "1"
ACC = DATA / "accounting_chars.parquet"
BE_COLS = ["be_incl", "be_excl", "be_excl_q"]


def _src(rel):
    return (ROOT / rel).read_text()


def test_every_book_equity_denominator_goes_through_positive_be():
    s = _src("reference_pipeline/build_accounting_chars.py")
    assert "def positive_be(" in s and "be.where(be > 0)" in s
    # no book-equity variable divides with only the zero removed
    old = re.findall(r'(be_(?:incl|excl)(?:_q)?"\]|_beq|_be)\)?\.replace\(0, np\.nan\)', s)
    assert not old, f"book equity with only zero removed: {old}"
    for needle in ['/ positive_be(a["be_excl"])', 'den_fin = positive_be(a["be_excl"])',
                   '/ positive_be(link["be_excl_q"])', 'positive_be(link["be_incl"]) * _fx', '/ positive_be(_beq)',
                   '/ positive_be(_be)']:
        assert s.count(needle) == 1, needle


def test_oracle2_and_audit_follow_the_same_rule():
    j = _src("reference_pipeline/build_jkp_firm_chars.py")
    assert 'o["be_x"] = be.where(be > 0)' in j
    a = _src("tools/audit_2026_10_06_accounting.py")
    assert a.count("if den > 0 else np.nan") == 3 and "if be_incl(ar) > 0 else np.nan" in a
    assert "if den != 0 else np.nan" not in a


def _acc():
    if not ACC.exists():
        if REQUIRE:
            pytest.fail("accounting_chars.parquet missing although REQUIRE_BUILT_DATA=1")
        pytest.skip("accounting_chars.parquet not built")
    import pyarrow.parquet as pq
    names = pq.read_schema(ACC).names
    if not set(BE_COLS) <= set(names):
        if REQUIRE:
            pytest.fail("accounting_chars.parquet lacks the NBE audit columns: rebuild it (18 Oct 2026)")
        pytest.skip("accounting_chars.parquet built before 18 Oct 2026 (no be_* audit columns)")
    return pd.read_parquet(ACC, columns=["cusip", "date", "gvkey", "bp", "bk_lev", "bk_lev_q", "prof", "prof_chg",
                                         "prof_branch", "a_datadate"] + BE_COLS)


def test_built_ratios_missing_where_book_equity_is_not_positive():
    d = _acc()
    fin = d.prof_branch.isin(["bank", "other_financial"])
    checks = {"bk_lev": d.be_excl <= 0, "bk_lev_q": d.be_excl_q <= 0, "bp": d.be_incl <= 0,
              "prof (financial)": fin & (d.be_excl <= 0), "prof_chg (financial)": fin & (d.be_excl <= 0)}
    col = {"prof (financial)": "prof", "prof_chg (financial)": "prof_chg"}
    bad = {k: int(d.loc[m, col.get(k, k)].notna().sum()) for k, m in checks.items()}
    assert all(v == 0 for v in bad.values()), bad
    assert int((d.be_excl <= 0).sum()) > 0, "no book equity at or below zero at all: the test would prove nothing"


def test_oracle2_ratios_never_negative():
    for f in ("jkp_firm_chars.parquet", "jkp_firm_chars_o2link.parquet"):
        p = DATA / f
        if not p.exists():
            continue
        import pyarrow.parquet as pq
        cols = [c for c in pq.read_schema(p).names if c.split("_o2l")[0] in ("jf_bk_lev", "jf_bp")]
        x = pd.read_parquet(p, columns=cols)
        neg = {c: int((x[c] < 0).sum()) for c in cols}
        assert all(v == 0 for v in neg.values()), (f, neg)


@pytest.mark.slow
def test_financial_profitability_recomputed_from_raw_ccm():
    """The bank branch (REVT - TCOE + DP) / BE_excl and the other-financial branch
    (REVT - XT + DP) / BE_excl, recomputed by the audit's own code for up to 6 window bond-months of each branch (seed 0),
    including those whose book equity is at or below zero, which must be missing."""
    d = _acc()
    d["date"] = (pd.to_datetime(d["date"]) + pd.offsets.MonthEnd(0)).dt.normalize()
    w = d[(d.date >= "2003-08-01") & (d.date <= "2020-09-30") & d.gvkey.notna() & d.a_datadate.notna()]
    picks = []
    for br in ("bank", "other_financial"):
        x = w[w.prof_branch == br].drop_duplicates(["gvkey", "a_datadate"])
        neg = x[x.be_excl <= 0]
        picks.append(neg.sample(min(2, len(neg)), random_state=0))
        picks.append(x[x.be_excl > 0].sample(min(4, (x.be_excl > 0).sum()), random_state=0))
    s = pd.concat(picks)
    assert (s.prof_branch == "bank").sum() >= 3 and (s.prof_branch == "other_financial").sum() >= 3, s.prof_branch.value_counts()
    sys.path.insert(0, str(ROOT / "tools"))
    import audit_2026_10_06_accounting as au
    A, _ = au.annual(sorted(set(s.gvkey.astype(int))))
    out = []
    for _, r in s.iterrows():
        ar = au.pick_annual(A, int(r.gvkey), r.date)
        assert ar is not None and pd.Timestamp(ar.datadate) == pd.Timestamp(r.a_datadate), (r.cusip, r.date)
        v, br = au.prof_of(A, int(r.gvkey), int(ar.fyear))
        assert br == r.prof_branch, (r.cusip, r.date, br, r.prof_branch)
        ok = (np.isnan(v) and pd.isna(r.prof)) or (pd.notna(r.prof) and np.isclose(v, r.prof, rtol=1e-6, atol=1e-9))
        out.append((r.cusip, r.date.date(), br, r.be_excl, v, r.prof, ok))
    tab = pd.DataFrame(out, columns=["cusip", "date", "branch", "be_excl", "recomputed", "built", "equal"])
    print("\n" + tab.to_string())
    assert tab.equal.all(), tab[~tab.equal]
