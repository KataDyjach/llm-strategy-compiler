"""Four places with their own tests. The fourth, the Profitability of financial firms, is in tests/test_nbe_2026_10_18.py (recomputed from the raw CCM
files for bank and other-financial bond-months) and tests/test_characteristic_formulas.py (the other-financial hand formula).

1. Oracle 1's universe kpp_index (pipeline.kpp_index_rules): each of the five rules at its boundary.
2. DEF and TERM (data/def_term.parquet, build_def_term.py): TERM = 20-year government return minus RF, DEF = long
   investment-grade corporate return minus the same government return; both legs and RF checked against their sources,
   and the corporate leg recomputed independently for three months.
3. The OAS engine's constants (oas_engine.py): Hull-White mean reversion 0.05, short-rate volatility 0.01, the lattice
   steps of build_oas.py, the values the resolution layer states, and the engine's own behavioural self-test.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT / "reference_pipeline"))


# ---------------------------------------------------------------- 1. kpp_index
def test_kpp_index_rules_at_their_boundaries():
    import pipeline as P
    rows = [  # cusip, fce_val (thousands), rating, coupon_type, years at issue, private placement, 144A, OUT by rule
        ("IG_AT_MIN", 250_000, 10, "F", 1.5, "N", "N", None),
        ("IG_BELOW", 249_999, 10, "F", 5.0, "N", "N", "face value below the index minimum ($250m IG, $100m HY)"),
        ("HY_AT_MIN", 100_000, 11, "F", 5.0, "N", "N", None),
        ("HY_BELOW", 99_999, 11, "F", 5.0, "N", "N", "face value below the index minimum ($250m IG, $100m HY)"),
        ("PP_NOT_144A", 500_000, 5, "F", 5.0, "Y", "N", "private placement, not 144A"),
        ("PP_144A", 500_000, 5, "F", 5.0, "Y", "Y", None),
        ("FLOATING", 500_000, 5, "V", 5.0, "N", "N", "coupon not fixed"),
        ("ZERO_COUPON", 500_000, 5, "Z", 5.0, "N", "N", None),          # original-issue zero coupon: kept
        ("NO_COUPON_TYPE", 500_000, 5, None, 5.0, "N", "N", "coupon not fixed"),
        ("SHORT_AT_ISSUE", 500_000, 5, "F", 1.45, "N", "N", "under 18 months to maturity at issue"),
        ("UNRATED", 500_000, np.nan, "F", 5.0, "N", "N", "no rating"),
    ]
    df = pd.DataFrame({"cusip": [r[0] for r in rows], "fce_val": [r[1] for r in rows],
                       "rating": [r[2] for r in rows]}, index=np.arange(100, 100 + len(rows)))   # a non-default index
    ct = pd.DataFrame({"cusip": [r[0] for r in rows], "coupon_type": [r[3] for r in rows]})
    off = pd.Timestamp("2010-01-01")
    iss = pd.DataFrame({"cusip": [r[0] for r in rows], "offering_date": off,
                        "maturity": [off + pd.Timedelta(days=round(r[4] * 365.25)) for r in rows],
                        "private_placement": [r[5] for r in rows], "rule_144a": [r[6] for r in rows]})
    rules = P.kpp_index_rules(df, ct, iss)
    assert len(rules) == 5
    for k, r in enumerate(rows):
        out = [name for name, v in rules.items() if v[k]]
        if r[7] is None:
            assert out == [], (r[0], out)
        else:
            assert r[7] in out, (r[0], out)
    # the unrated bond-month is also held to the $100 million minimum, so it fails only the rating rule here
    assert [n for n, v in rules.items() if v[10]] == ["no rating"]


def test_kpp_index_is_the_primary_universe_and_calls_the_function():
    src = (ROOT / "reference_pipeline" / "pipeline.py").read_text()
    assert 'PRIMARY_UNIVERSE = "kpp_index"' in src
    assert src.count("_rules = kpp_index_rules(df, _ct, _iss)") == 1


# ---------------------------------------------------------------- 2. DEF and TERM
@pytest.fixture(scope="module")
def dt():
    p = DATA / "def_term.parquet"
    if not p.exists():
        pytest.skip("def_term.parquet not built")
    d = pd.read_parquet(p)
    d["date"] = (pd.to_datetime(d["date"]) + pd.offsets.MonthEnd(0)).dt.normalize()
    return d.set_index("date")


def test_term_and_def_are_the_differences_of_their_legs(dt):
    assert np.allclose(dt["term"], dt["govt20"] - dt["rf"], atol=1e-12)
    assert np.allclose(dt["def_"], dt["corp_ig_long"] - dt["govt20"], atol=1e-12)


def test_government_leg_and_rf_come_from_their_sources(dt):
    t = pd.read_csv(DATA / "CRSP TREASURIES - Fixed Term Indexes.csv", usecols=["KYTREASNOX", "MCALDT", "TMRETADJ"])
    t = t[t.KYTREASNOX == 2000008].dropna(subset=["MCALDT"])
    t["date"] = (pd.to_datetime(t["MCALDT"]) + pd.offsets.MonthEnd(0)).dt.normalize()
    g = t.set_index("date")["TMRETADJ"] / 100.0                    # per cent -> decimal
    x = dt.join(g.rename("g_src"), how="left")
    assert x["g_src"].notna().all() and np.allclose(x["govt20"], x["g_src"], atol=1e-12)
    ff = pd.read_csv(DATA / "F-F_Research_Data_Factors 2.csv", skiprows=4, names=["ym", "mkt", "smb", "hml", "rf"])
    ff = ff[ff["ym"].astype(str).str.fullmatch(r"\s*\d{6}\s*")].copy()
    ff["date"] = (pd.to_datetime(ff["ym"].astype(str).str.strip(), format="%Y%m") + pd.offsets.MonthEnd(0)).dt.normalize()
    rf = ff.drop_duplicates("date").set_index("date")["rf"].astype(float) / 100.0
    y = dt.join(rf.rename("rf_src"), how="left")
    assert y["rf_src"].notna().all() and np.allclose(y["rf"], y["rf_src"], atol=1e-12)


def test_corporate_leg_recomputed_for_three_months(dt):
    """The face-value-weighted total return of bonds rated BBB- or better (rating <= 10) at the end of the previous month,
    with at least ten years to maturity, weights the previous month's face value (the build's rules, build_def_term.py)."""
    p = pd.read_parquet(DATA / "main_panel_2025.parquet", columns=["cusip", "date", "ret_vw", "fce_val", "tmat"])
    f = pd.read_parquet(DATA / "fisd_chars.parquet", columns=["cusip", "date", "rating"])
    for z in (p, f):
        z["date"] = (pd.to_datetime(z["date"]) + pd.offsets.MonthEnd(0)).dt.normalize()
        z["cusip"] = z["cusip"].astype(str).str.strip().str.upper()
    months = sorted(dt.index[1:])
    rng = np.random.default_rng(0)
    for m in rng.choice(months, size=3, replace=False):
        m = pd.Timestamp(m); prev = (m - pd.offsets.MonthEnd(1)).normalize()
        cur = p[p.date == m]
        r = f[f.date == prev][["cusip", "rating"]]
        w = p[p.date == prev][["cusip", "fce_val"]].rename(columns={"fce_val": "w"})
        x = cur.merge(r, on="cusip", how="left").merge(w, on="cusip", how="left")
        x = x[(x.rating <= 10) & (x.tmat >= 10.0) & x.ret_vw.notna() & (x.w > 0)]
        mine = float(np.average(x.ret_vw, weights=x.w))
        assert abs(mine - dt.loc[m, "corp_ig_long"]) < 1e-9, (m, mine, dt.loc[m, "corp_ig_long"])
        assert int(dt.loc[m, "n_bonds"]) == len(x), (m, len(x))


# ---------------------------------------------------------------- 3. the OAS engine's constants
def test_oas_engine_constants_and_the_ledger_agree():
    import build_oas as bo
    import oas_engine as oe
    assert (oe.A_MEANREV, oe.SIGMA_SHORT, oe.DT) == (0.05, 0.01, 0.5)
    assert bo.LATTICE_DT == {1: 0.5, 2: 0.5, 4: 0.25, 12: 1.0 / 12.0}
    L = json.loads((ROOT / "reference_pipeline" / "strategy_resolution.json").read_text())
    txt = json.dumps(L["characteristics"]["Spread"]) + json.dumps(L["characteristics"]["Duration"])
    m = re.search(r"mean reversion (0\.\d+) and short-rate volatility (0\.\d+)", txt)
    assert m, "the ledger no longer states the lattice parameters"
    assert (float(m.group(1)), float(m.group(2))) == (oe.A_MEANREV, oe.SIGMA_SHORT)


def test_oas_engine_self_test_passes(capsys):
    import oas_engine as oe
    oe._self_test()
    out = capsys.readouterr().out
    assert out.count("OK") == 5, out      # all five checks of _self_test ran and passed     # bullet OAS = z-spread for any (a, sigma); the tree reprices the curve; calls lower the OAS
