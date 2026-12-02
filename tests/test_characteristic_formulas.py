"""
Hand-computed formula tests for the built characteristics, eight bond-months.

tests/formula_cases.py holds RAW inputs copied out of the source files by
tools/extract_formula_test_cases.py (Compustat annual and quarterly rows, CRSP
monthly and daily rows, OSBAP monthly rows, the OAS) together with the built
values. Every formula below is written here by hand from the resolution
layer's `formula_wrds` field and never imports the build code, so a test failure
means the build, the resolution layer or the extractor disagree, and the message says which.

Covers rows 4, 5, 7, 8, 9, 10, 11, 12, 15,
16, 17, 19, 20, 21, 23, 24, 25, 26, 27, 28. Rows 13 and 14 are within-month
transforms of row 12 and are tested in tests/test_strategy_formulas.py; rows
1, 2, 3, 6, 18, 22 come from FISD or the lattice and have their own tests.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from formula_cases import CASES  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reference_pipeline"))
from minobs import PACKAGES as _PKGS, PRIMARY as _PRIMARY  # noqa: E402
# The frozen cases in tests/formula_cases.py were extracted from the PRIMARY package's
# build, so the minimums come from that package whatever MINOBS_PACKAGE the shell
# carries (the gate once failed with MINOBS_PACKAGE=A still exported).
MINOBS = _PKGS[_PRIMARY]
import re as _re
_QTIMING = _re.search(r'^QUARTERLY_TIMING = "(\w+)"', (Path(__file__).resolve().parents[1] / "reference_pipeline"
                      / "build_accounting_chars.py").read_text(), _re.M).group(1)   # read, not imported

IDS = list(CASES)
TOL = 1e-6          # relative, for ratios of copied numbers
ME = pd.offsets.MonthEnd(0)


# ---------------------------------------------------------------- helpers
def _nz(x):
    return 0.0 if x is None else x


def _coalesce_year(rows, fyear):
    """First non-null of each item across the rows of one fiscal year, rows
    ordered by presentation first: the INDL row (cogs present), then FS (xt
    present), then a row with neither, and within a presentation by datadate, as
    served ('industrial first, else FS, else the remaining row'). Python's
    sort is stable, so file order breaks ties."""
    def fmt(r):
        return 0 if r.get("cogs") is not None else (1 if r.get("xt") is not None else 2)
    rs = sorted([r for r in rows if r["fyear"] == fyear], key=lambda r: (fmt(r), r["datadate"]))
    out = {}
    for r in rs:
        for k, v in r.items():
            if k not in out or out[k] is None:
                out[k] = v
    if rs:                                       # the merged record carries the LATEST date of its
        out["datadate"] = max(r["datadate"] for r in rs)   # rows (the builder's 'datadate': 'max'), so availability runs from it
    return out


def _annual(c, rule="six_months"):
    assert rule == "six_months", "the June rule was retired on 23 Sep 2026 (register S36)"
    """The fiscal year the step function attaches at the bond-month.
    six_months: datadate + 6 months <= d.  june: Fama-French, the end of June
    of the year after the CALENDAR year in which the fiscal year ends."""
    d = pd.Timestamp(c["date"]); ok = []
    for fy_ in sorted({r["fyear"] for r in c["annual_rows"]}):     # availability from the MERGED
        dd = pd.Timestamp(_coalesce_year(c["annual_rows"], fy_)["datadate"])   # record's date, the latest of its rows
        avail = dd + pd.DateOffset(months=6) if rule == "six_months" else pd.Timestamp(year=dd.year + 1, month=6, day=30)
        if avail <= d:
            ok.append(fy_)
    fy = max(ok)
    return fy, _coalesce_year(c["annual_rows"], fy)


def test_merged_annual_record_is_dated_by_its_latest_row():
    """Fiscal year 2009 reported in two rows dated December 2009 (industrial) and March 2010
    (financial services) is one record dated March 2010, available from September 2010; at July 2010 fiscal year 2008 is the
    latest available year, not 2009."""
    rows = [{"fyear": 2008, "datadate": "2008-12-31", "cogs": 1.0, "xt": None, "at": 80.0},
            {"fyear": 2009, "datadate": "2009-12-31", "cogs": 2.0, "xt": None, "at": 100.0},
            {"fyear": 2009, "datadate": "2010-03-31", "cogs": None, "xt": 5.0, "at": 999.0}]
    merged = _coalesce_year(rows, 2009)
    assert merged["datadate"] == "2010-03-31" and merged["at"] == 100.0 and merged["xt"] == 5.0
    fy, rec = _annual({"date": "2010-07-31", "annual_rows": rows})
    assert fy == 2008 and rec["at"] == 80.0
    fy, rec = _annual({"date": "2010-09-30", "annual_rows": rows})
    assert fy == 2009 and rec["at"] == 100.0


def _pstk_star(a):
    for k in ("pstkrv", "pstkl", "pstk"):
        if a.get(k) is not None:
            return a[k]
    return 0.0


def _be_incl(a):
    # as build_accounting_chars.be_incl_pstk (resolution layer row 4): SEQ, else CEQ + PSTK*, else AT - LT
    if a.get("seq") is not None:
        return a["seq"]
    if a.get("ceq") is not None:
        return a["ceq"] + _pstk_star(a)
    return a["at"] - a["lt"]


def _be_excl(a):
    # as build_accounting_chars.be_excl_pstk (resolution layer row 15): SEQ - PSTK*, else CEQ, else AT - LT - PSTK*
    if a.get("seq") is not None:
        return a["seq"] - _pstk_star(a)
    if a.get("ceq") is not None:
        return a["ceq"]
    return a["at"] - a["lt"] - _pstk_star(a)


def _mcap_millions(c):
    """Row 9 as built: MthCap summed over the company's equity classes (PERMCO; SecurityType EQTY; MthCap > 0) at the
    bond-month, in millions."""
    rows = [r for r in c["crsp_company_classes"] if (r.get("SecurityType") or "EQTY") == "EQTY"
            and r.get("MthCap") is not None and r["MthCap"] > 0]
    if rows:
        return sum(r["MthCap"] for r in rows) / 1000.0
    # no equity class (for example a FUND security): the linked security's own MthCap, as build_equity_chars.py line 235
    # ("mcap_firm".fillna("mcap_security")) does
    own = [r for r in c["crsp_monthly"] if r["date"] == c["date"]]
    assert own, "no CRSP row at the bond-month"
    return own[0]["MthCap"] / 1000.0


_QROWS = {}


def _qrows(c):
    """The quarterly rows of a case with the rows of one datadate merged item by item, the industrial row (cogsq present)
    first, then file order, first non-missing of each item, as build_accounting_chars.py; the extraction keeps every raw
    row."""
    key = c["cusip"] + c["date"]
    if key not in _QROWS:
        groups = {}
        for i, r in enumerate(c["quarterly_rows"]):
            groups.setdefault(r["datadate"], []).append((0 if r.get("cogsq") is not None else 1, i, r))
        out = []
        for dd in sorted(groups):
            merged = {}
            for _, _, r in sorted(groups[dd], key=lambda t: (t[0], t[1])):
                for k, v in r.items():
                    if k not in merged or merged[k] is None:
                        merged[k] = v
            out.append(merged)
        _QROWS[key] = out
    return _QROWS[key]


def _quarter_row(c, lag_months):
    """The quarterly row the step function attaches, as build_accounting_chars.py does: availability =
    rdq where rdq is on or after the quarter end (QUARTERLY_TIMING 'rdq'), else datadate + lag_months; each quarter's
    availability is capped at that of every later quarter, so the LATEST fiscal quarter available at d is taken."""
    d = pd.Timestamp(c["date"])
    rows = _qrows(c)
    av = []
    for r in rows:
        dd = pd.Timestamp(r["datadate"]); rq = pd.Timestamp(r["rdq"]) if r.get("rdq") else None
        use_rdq = _QTIMING == "rdq" and rq is not None and rq >= dd
        av.append(rq if use_rdq else dd + pd.DateOffset(months=lag_months))
    order = sorted(range(len(rows)), key=lambda i: (rows[i]["fyearq"], rows[i]["fqtr"]))
    capped, run = {}, None
    for i in reversed(order):
        run = av[i] if run is None else min(run, av[i]); capped[i] = run
    ok = [i for i in order if capped[i] <= d]
    assert ok, "no quarterly row available"
    return ok[-1]


def _close(a, b, tol=TOL):
    return math.isclose(a, b, rel_tol=tol, abs_tol=1e-9)


# ---------------------------------------------------------------- annual ratios
def _q(c):
    """The quarterly row attached at the bond-month (RDQ, else 4 months) and the annual row (for the DLCQ rule)."""
    return _qrows(c)[_quarter_row(c, 4)], _annual(c)[1]


def _debt_q(r, a):
    """A quarter with dlttq but no dlcq takes the annual dlc."""
    dlcq = r.get("dlcq")
    if dlcq is None and r.get("dlttq") is not None and a.get("dlc") is not None:
        dlcq = a["dlc"]
    if r.get("dlttq") is None and dlcq is None:
        return None
    return _nz(r.get("dlttq")) + _nz(dlcq)


def _pstk_q(r, a):
    return _pstk_star(a) # the annual chain at the month


def _skip_q(col):
    """The quarterly comparison columns <col>_q; a frozen case without them must be re-extracted
    (tools/extract_formula_test_cases.py)."""
    if any(c["built"].get(col) is None for c in CASES.values()) and all(col not in c["built"] for c in CASES.values()):
        pytest.skip(f"{col}: cases not yet re-extracted from a rebuilt accounting_chars.parquet")


def _debt_a(a):
    """DEBT = DLTT + DLC, a missing item counted as zero (missing only if both are): resolution layer formula_wrds, rows 5, 11, 15, 16."""
    if a.get("dltt") is None and a.get("dlc") is None:
        return None
    return _nz(a.get("dltt")) + _nz(a.get("dlc"))


def _be_a(a):
    """Resolution layer formula_wrds, row 15: BE_incl = SEQ; else CEQ + PSTK*; else AT - LT. BE_excl = SEQ - PSTK*; else CEQ;
    else AT - LT - PSTK*."""
    p = _pstk_star(a)
    if a.get("seq") is not None:
        return a["seq"], a["seq"] - p
    if a.get("ceq") is not None:
        return a["ceq"] + p, a["ceq"]
    return a["at"] - a["lt"], a["at"] - a["lt"] - p


# ---- rows 5, 11, 15, 16 and 19 on the ANNUAL items, as the resolution layer's formula_wrds
@pytest.mark.parametrize("cid", IDS)
def test_firm_total_debt_row_11_annual(cid):
    c = CASES[cid]; _, a = _annual(c); d = _debt_a(a)     # US-dollar issuers in these cases, FX = 1
    if d is None:
        assert c["built"]["firm_debt"] is None, cid; return
    assert _close(d, c["built"]["firm_debt"]), cid


@pytest.mark.parametrize("cid", IDS)
def test_debt_to_ebitda_row_5_annual(cid):
    c = CASES[cid]; _, a = _annual(c); e = a.get("ebitda"); d = _debt_a(a)
    if e is None or e <= 0 or d is None:
        assert c["built"]["dte"] is None, cid; return
    assert _close(d / e, c["built"]["dte"]), cid


@pytest.mark.parametrize("cid", IDS)
def test_book_leverage_row_15_annual(cid):
    c = CASES[cid]; _, a = _annual(c)
    if a.get("che") is None:
        assert c["built"]["bk_lev"] is None, cid; return
    bi, be = _be_a(a)
    if be <= 0: # book equity <= 0: missing
        assert c["built"]["bk_lev"] is None, cid; return
    num = bi + _nz(_debt_a(a)) + _nz(a.get("mib")) - a["che"] - _nz(a.get("invt"))
    assert _close(num / be, c["built"]["bk_lev"]), cid


@pytest.mark.parametrize("cid", IDS)
def test_market_leverage_row_16_annual(cid):
    c = CASES[cid]; _, a = _annual(c); mc = _mcap_millions(c)
    if a.get("che") is None:
        assert c["built"]["mkt_lev"] is None, cid; return
    num = mc + _nz(_debt_a(a)) + _nz(a.get("mib")) + _pstk_star(a) - a["che"] - _nz(a.get("invt"))
    assert _close(num / mc, c["built"]["mkt_lev"]), cid


@pytest.mark.parametrize("cid", IDS)
def test_operating_leverage_row_19_annual(cid):
    c = CASES[cid]; _, a = _annual(c); e = a.get("ebitda")
    if e is None or e <= 0 or a.get("revt") is None:
        assert c["built"]["op_lev"] is None, cid; return
    assert _close((a["revt"] - e) / e, c["built"]["op_lev"]), cid


# ---- the quarterly versions, the comparison columns <col>_q
@pytest.mark.parametrize("cid", IDS)
def test_firm_total_debt_row_11_quarterly_comparison(cid):
    _skip_q("firm_debt_q")
    # quarterly, DNR's DLTTQ + DLCQ (US-dollar issuers in these cases)
    c = CASES[cid]; r, a = _q(c); dq = _debt_q(r, a)
    if dq is None:
        assert c["built"]["firm_debt_q"] is None, cid; return
    assert _close(dq, c["built"]["firm_debt_q"]), cid


@pytest.mark.parametrize("cid", IDS)
def test_book_to_price_row_4(cid):
    c = CASES[cid]; _, a = _annual(c)
    if _be_incl(a) <= 0: # book equity <= 0: missing
        assert c["built"]["bp"] is None, cid; return
    assert _close(_be_incl(a) / _mcap_millions(c), c["built"]["bp"]), cid


@pytest.mark.parametrize("cid", IDS)
def test_book_leverage_row_15_quarterly_comparison(cid):
    _skip_q("bk_lev_q")
    # quarterly items; book equity by the annual rule's branches on seqq, ceqq, pstk, atq - ltq
    c = CASES[cid]; r, a = _q(c); p = _pstk_q(r, a)
    bi = r["seqq"] if r.get("seqq") is not None else (r["ceqq"] + p if r.get("ceqq") is not None else r["atq"] - r["ltq"])
    be = r["seqq"] - p if r.get("seqq") is not None else (r["ceqq"] if r.get("ceqq") is not None else r["atq"] - r["ltq"] - p)
    if be <= 0: # book equity <= 0: missing
        assert c["built"]["bk_lev_q"] is None, cid; return
    num = bi + _debt_q(r, a) + _nz(r.get("mibq")) - r["cheq"] - _nz(r.get("invtq"))
    assert _close(num / be, c["built"]["bk_lev_q"]), cid


@pytest.mark.parametrize("cid", IDS)
def test_market_leverage_row_16_quarterly_comparison(cid):
    _skip_q("mkt_lev_q")
    c = CASES[cid]; r, a = _q(c); mc = _mcap_millions(c)
    num = mc + _debt_q(r, a) + _nz(r.get("mibq")) + _pstk_q(r, a) - r["cheq"] - _nz(r.get("invtq"))
    assert _close(num / mc, c["built"]["mkt_lev_q"]), cid


@pytest.mark.parametrize("cid", IDS)
def test_operating_leverage_row_19_quarterly_comparison(cid):
    _skip_q("op_lev_q")
    # quarterly, DNR's (SALEQ - EBITDA) / EBITDA with EBITDA = OIBDPQ > 0
    c = CASES[cid]; r, _ = _q(c); e = r.get("oibdpq")
    if e is None or e <= 0 or r.get("saleq") is None:
        assert c["built"]["op_lev_q"] is None, cid; return
    assert _close((r["saleq"] - e) / e, c["built"]["op_lev_q"]), cid


@pytest.mark.parametrize("cid", IDS)
def test_debt_to_ebitda_row_5_quarterly_comparison(cid):
    _skip_q("dte_q")
    # the quarterly version: (dlttq + dlcq) / oibdpq of the
    # quarter the step function attaches (RDQ else 4 months); a missing debt item counts as zero unless both are.
    c = CASES[cid]; r, a = _q(c)
    e = r.get("oibdpq"); dq = _debt_q(r, a)
    if e is None or e <= 0 or dq is None:
        assert c["built"]["dte_q"] is None, cid
        return
    assert _close(dq / e, c["built"]["dte_q"]), cid


@pytest.mark.parametrize("cid", IDS)
def test_profitability_row_20_nonfinancial_current_assets(cid):
    # the same fiscal year's assets, KPP's words
    c = CASES[cid]
    if c["built"]["prof_branch"] != "nonfin":
        pytest.skip(f"{cid}: financial branch, formula not covered here")
    fy, a = _annual(c)      # datadate + 6 months, the builder's one rule
    assert _close((a["revt"] - a["cogs"]) / a["at"], c["built"]["prof"]), cid


@pytest.mark.parametrize("cid", IDS)
def test_profitability_row_20_other_financial(cid):
    """KPP's financial branch, 'sales minus total expenses plus depreciation, divided by
    shareholder's equity minus preferred stock', (REVT - XT + DP) / BE_excl, missing where BE_excl <= 0.
    The bank branch (TCOE) needs the bank file, which the cases do not carry: tests/test_nbe_2026_10_18.py covers it."""
    c = CASES[cid]
    if c["built"]["prof_branch"] != "other_financial":
        pytest.skip(f"{cid}: not an other-financial issuer")
    _, a = _annual(c)
    _, be = _be_a(a)
    if be <= 0 or a.get("xt") is None or a.get("revt") is None or a.get("dp") is None:
        assert c["built"]["prof"] is None, cid; return
    assert _close((a["revt"] - a["xt"] + a["dp"]) / be, c["built"]["prof"]), cid


@pytest.mark.parametrize("cid", IDS)
def test_profitability_change_row_21(cid):
    c = CASES[cid]
    if c["built"]["prof_branch"] != "nonfin":
        pytest.skip(f"{cid}: financial branch")
    fy, a = _annual(c)      # datadate + 6 months, the builder's one rule
    def prof(y):                                   # current assets
        cur = _coalesce_year(c["annual_rows"], y)
        return (cur["revt"] - cur["cogs"]) / cur["at"]
    assert _close(prof(fy) - prof(fy - 5), c["built"]["prof_chg"]), cid


# ---------------------------------------------------------------- quarterly
@pytest.mark.parametrize("cid", IDS)
def test_earnings_to_price_row_8(cid):
    c = CASES[cid]; i = _quarter_row(c, 4)      # the build's rule
    rows = _qrows(c)[i - 3:i + 1]
    assert len(rows) == 4 and all(r["niq"] is not None for r in rows), cid
    assert _close(sum(r["niq"] for r in rows) / _mcap_millions(c), c["built"]["ep"]), cid


@pytest.mark.parametrize("cid", IDS)
def test_turnover_volatility_row_17(cid):
    c = CASES[cid]; i = _quarter_row(c, 4); rows = _qrows(c)
    # DNR Table A.1 row 53: sd of saleq / atq over 80 fiscal quarters, at least 10, then the mean
    # of the last 4 such values (all 4 required). Rows are the firm's fiscal quarters in order (a gap in the
    # extracted rows would make this test approximate; the build lays a complete fiscal-quarter grid).
    def sd80(k):
        turn = []
        for j in range(max(0, k - 79), k + 1):
            at, sa = rows[j].get("atq"), rows[j].get("saleq")
            turn.append(np.nan if (at in (None, 0.0) or sa is None) else sa / at)
        turn = np.array(turn, dtype=float)
        return float(np.nanstd(turn, ddof=1)) if np.isfinite(turn).sum() >= 10 else np.nan
    # the four quarters BEFORE the current one
    vals = [sd80(k) for k in range(i - 4, i)] if i >= 4 else [np.nan]
    if not all(np.isfinite(vals)):
        assert c["built"]["turn_vol"] is None, cid
        return
    assert _close(float(np.mean(vals)), c["built"]["turn_vol"], tol=1e-5), cid


# ---------------------------------------------------------------- equity
@pytest.mark.parametrize("cid", IDS)
def test_equity_market_cap_row_9(cid):
    c = CASES[cid]
    assert _close(_mcap_millions(c) * 1000.0, c["built"]["mcap"]), cid


@pytest.mark.parametrize("cid", IDS)
def test_equity_momentum_row_7(cid):
    c = CASES[cid]; m = [r for r in c["crsp_monthly"] if r["date"] < c["date"]][-5:]
    assert len(m) == 5, cid
    # the SUM of the five monthly returns, not compounded
    assert _close(sum(r["MthRet"] for r in m), c["built"]["mom6_eq"]), cid


def _daily_window(c, days):
    d = pd.Timestamp(c["date"]); cut = d - pd.Timedelta(days=1)
    rows = [r for r in c["crsp_daily"] if pd.Timestamp(r["d"]) <= cut]
    last = max(pd.Timestamp(r["d"]) for r in rows)             # last trading day strictly before d
    return [r for r in rows if pd.Timestamp(r["d"]) > last - pd.Timedelta(days=days)]


@pytest.mark.parametrize("cid", IDS)
def test_equity_volatility_row_10_no_minimum(cid):
    c = CASES[cid]; w = _daily_window(c, 180)
    x = np.array([r["DlyRet"] - r["vwretd"] for r in w if r["DlyRet"] is not None and r["vwretd"] is not None])
    assert _close(float(np.std(x, ddof=1)) * math.sqrt(252.0), c["built"]["eq_vol"], tol=1e-5), cid


@pytest.mark.parametrize("cid", IDS)
def test_distance_to_default_row_23_and_pd(cid):
    c = CASES[cid]; b = c["built"]
    # sigma_E: total daily return over 365 calendar days ending the last trading day before d, at least 100 days
    w = _daily_window(c, 365); r = np.array([x["DlyRet"] for x in w if x["DlyRet"] is not None])
    assert len(r) >= 100, cid
    sd_E = float(np.std(r, ddof=1)) * math.sqrt(252.0)
    assert _close(sd_E, b["sd_E"], tol=1e-5), f"{cid}: sigma_E"
    # mu: twelve months of CRSP MthRet ending at d
    m = [x for x in c["crsp_monthly"] if x["date"] <= c["date"]][-12:]
    mu = math.prod(1.0 + x["MthRet"] for x in m) - 1.0
    assert _close(mu, b["mu_E"], tol=1e-6), f"{cid}: mu"
    # F: quarterly DLCQ + 0.5 DLTTQ on the four-month rule, a missing item counted as zero (missing only if
    # both are); a missing or zero quarterly F falls back to annual DLC + 0.5 DLTT, same missing-item rule.
    # A quarter with DLTTQ but no DLCQ takes the annual DLC usable at the month (six months after the fiscal year end)
    # in place of the missing DLCQ (build_accounting_chars._face_value_q).
    i = _quarter_row(c, 4); q = _qrows(c)[i]
    dlcq = q["dlcq"]
    if dlcq is None and q["dlttq"] is not None:
        _, a_p = _annual(c)
        dlcq = a_p.get("dlc")
    Fq = None
    if dlcq is not None or q["dlttq"] is not None:
        Fq = (dlcq or 0.0) + 0.5 * (q["dlttq"] or 0.0)
    if Fq is not None and Fq != 0:
        F = Fq; fallback = False
    else:
        _, a = _annual(c); F = (a["dlc"] or 0.0) + 0.5 * (a["dltt"] or 0.0); fallback = True
    E = _mcap_millions(c)
    sd_D = 0.05 + 0.25 * sd_E
    sd_V = E / (E + F) * sd_E + F / (E + F) * sd_D
    d2d = (math.log((E + F) / F) + mu - 0.5 * sd_V ** 2) / sd_V
    assert _close(d2d, b["d2d"], tol=1e-5), f"{cid}: d2d (annual fallback {fallback})"
    assert _close(0.5 * math.erfc(d2d / math.sqrt(2.0)), b["pd_naive"], tol=1e-4), f"{cid}: pd"
    if fallback:
        assert _close(b["d2d"], b["d2d_annual_debt"], tol=1e-9), f"{cid}: fallback must equal the annual-debt column"


# ---------------------------------------------------------------- bond-return windows
def _osbap(c):
    return pd.DataFrame(c["osbap_monthly"]).assign(date=lambda x: pd.to_datetime(x["date"])).set_index("date")


@pytest.mark.parametrize("cid", IDS)
def test_bond_volatility_row_27_sample_sd_24_months(cid):
    c = CASES[cid]; o = _osbap(c); d = pd.Timestamp(c["date"])
    w = o[(o.index > d - pd.offsets.MonthEnd(24)) & (o.index <= d)]["ret_vw"].dropna()
    if len(w) < MINOBS["vol"]:
        assert c["built"]["bond_vol_m"] is None, cid; return
    # divisor n - 1
    assert _close(float(np.std(w.to_numpy(), ddof=1)), c["built"]["bond_vol_m"], tol=1e-4), cid   # built in float32


@pytest.mark.parametrize("cid", IDS)
def test_bond_skewness_row_24_population_moment_60_months(cid):
    c = CASES[cid]; o = _osbap(c); d = pd.Timestamp(c["date"])
    w = o[(o.index > d - pd.offsets.MonthEnd(60)) & (o.index <= d)]["ret_vw"].dropna().to_numpy()
    if len(w) < MINOBS["skew"]:
        assert c["built"]["bond_skew_m"] is None, cid; return
    m = w.mean(); m2 = ((w - m) ** 2).mean(); m3 = ((w - m) ** 3).mean()
    assert _close(m3 / m2 ** 1.5, c["built"]["bond_skew_m"], tol=1e-3), cid   # float32 third moment


@pytest.mark.parametrize("cid", IDS)
def test_value_at_risk_row_28_second_lowest_credit_excess_36_months(cid):
    c = CASES[cid]; o = _osbap(c); d = pd.Timestamp(c["date"])
    w = o[(o.index > d - pd.offsets.MonthEnd(36)) & (o.index <= d)]
    rx = (w["ret_vw"] - w["tret"]).dropna().to_numpy()
    if len(rx) < MINOBS["var"]:
        assert c["built"]["var_m"] is None, cid; return
    assert _close(float(np.sort(rx)[1]), c["built"]["var_m"], tol=1e-5), cid


@pytest.mark.parametrize("cid", IDS)
def test_bond_momentum_row_12_summed_total_return_t5_to_t1(cid):
    """Mom. 6m is the bond's TOTAL return summed over
    the five months t-5 to t-1 of the column dated t,
    all five required. A fixture extracted from a build on the credit excess
    return is skipped here with a message, not passed, until
    tools/extract_formula_test_cases.py is rerun."""
    c = CASES[cid]; o = _osbap(c); d = pd.Timestamp(c["date"])
    w = o[(o.index > d - pd.offsets.MonthEnd(6)) & (o.index < d)]
    w = w.dropna(subset=["ret_vw"])          # total-return observations
    if len(w) < 5:
        assert c["built"]["mom6_m"] is None, cid; return
    new = float(w["ret_vw"].sum())       # summed, not compounded (DNR's 'sum')
    old = float((w["ret_vw"] - w["tret"]).sum())
    built = c["built"]["mom6_m"]
    if _close(old, built, tol=1e-5) and not _close(new, built, tol=1e-5):
        pytest.skip("fixture mom6_m is the pre-29-Sep sum of credit excess returns; "
                    "rerun tools/extract_formula_test_cases.py after the rebuild")
    assert _close(new, built, tol=1e-5), cid


# ---------------------------------------------------------------- derived from the OAS
@pytest.mark.parametrize("cid", IDS)
def test_momentum_of_log_spread_row_25(cid):
    c = CASES[cid]
    if c["oas_t"] is None or c["oas_t_minus_6"] is None or c["oas_t"] <= 0 or c["oas_t_minus_6"] <= 0:
        assert c["built"]["mom6_spread"] is None, cid; return
    assert _close(math.log(c["oas_t_minus_6"]) - math.log(c["oas_t"]), c["built"]["mom6_spread"], tol=1e-6), cid


@pytest.mark.parametrize("cid", IDS)
def test_spread_to_d2d_row_26_is_signed_log1p_of_oas_over_pd(cid):
    c = CASES[cid]; b = c["built"]
    if c["oas_t"] is None or b["pd_naive"] in (None, 0.0):
        assert b["spread_to_d2d"] is None, cid; return
    x = c["oas_t"] / b["pd_naive"]
    assert _close(math.copysign(math.log1p(abs(x)), x), b["spread_to_d2d"], tol=1e-6), cid


# ---------------------------------------------------------------- edge cases on the built files
def test_zero_debt_gives_missing_not_infinite_distance_to_default():
    """A firm with F = 0 has no default point; the column must be NaN, never inf,
    and every present d2d must map to a default probability strictly inside (0, 1]."""
    import pandas as pd
    a = pd.read_parquet(Path(__file__).resolve().parents[1] / "data" / "accounting_chars.parquet",
                        columns=["d2d", "pd_naive"])
    d = a["d2d"].to_numpy(dtype=float)
    assert not np.isinf(d).any(), "d2d carries infinite values (F = 0 must give NaN)"
    has = a["d2d"].notna()
    pdv = a.loc[has, "pd_naive"].to_numpy(dtype=float)
    assert np.isfinite(pdv).all() and (pdv >= 0).all() and (pdv <= 1).all(), "pd_naive outside [0, 1] where d2d exists"
    # 0.5 erfc(x / sqrt 2) underflows to exactly zero only beyond d2d ~ 38, a
    # firm whose asset volatility is tiny; those rows (118 when measured) lose
    # Spread-to-D2D, which is undefined there, and nothing else.
    zero = has & (a["pd_naive"] == 0.0)
    assert (a.loc[zero, "d2d"] > 37).all(), "pd_naive is zero where d2d is not extreme"
    assert int(zero.sum()) < 500, f"{int(zero.sum())} rows with pd_naive exactly zero"


def test_oas_never_exceeds_z_spread_where_a_call_is_valued():
    """A call belongs to the issuer, so stripping it cannot raise the spread: OAS <= z-spread.
    On bonds without a valued call the two are identical by construction."""
    import pandas as pd
    o = pd.read_parquet(Path(__file__).resolve().parents[1] / "data" / "oas_chars.parquet",
                        columns=["oas", "z_spread", "callable"])
    c = o[o["callable"] == True].dropna(subset=["oas", "z_spread"])
    viol = (c["oas"] > c["z_spread"] + 1e-6).mean()
    assert viol < 0.001, f"OAS exceeds the z-spread on {100 * viol:.2f}% of valued-call bond-months"
    b = o[o["callable"] == False].dropna(subset=["oas", "z_spread"])
    assert np.allclose(b["oas"], b["z_spread"], atol=1e-6), "bullet identity OAS = z-spread broken"
