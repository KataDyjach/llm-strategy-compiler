"""
Look-ahead guard on a random sample.

The seven guards of tests/test_lookahead_guards.py check one bond-month each, or indirectly; the formula tests use eight
frozen bond-months. Here every window characteristic of KPP's table is recomputed for a fresh random sample of
bond-months (seed fixed, so failures reproduce) from the raw monthly returns, using ONLY the months the definition
allows (the window ending at month t; months t-5 to t-1 for momentum), and the built value at month t must equal it.
A built value that used any later month would differ. The lag that moves each built value from month t to the
return of month t+1 is checked in every pipeline run for all 29 columns (pipeline.py, the self-check of Stage 1b).

Rows covered: 12 Mom. 6m, 14 Mom. 6m x ratings, 24 Bond skewness, 27 Bond volatility, 28 Value-at-risk, 29 VIX beta
and its credit-excess comparison column. Accounting rows have their own availability guard (guard 3) and hand-written
formula tests; rows 1 to 3, 6, 18 and 22 are copied from the panel or FISD at the same month.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT / "reference_pipeline"))
from minobs import PACKAGES, PRIMARY, WINDOWS  # noqa: E402

MIN = PACKAGES[PRIMARY]
N_SAMPLE = 300
SEED = 20261014
ME = pd.offsets.MonthEnd(0)


def _key(df):
    df["cusip"] = df["cusip"].astype("string").str.strip().str.upper()
    df["date"] = (pd.to_datetime(df["date"]) + ME).dt.normalize()
    return df


@pytest.fixture(scope="module")
def panel():
    p = DATA / "main_panel_2025.parquet"
    if not p.exists():
        pytest.skip("main panel not on disk")
    return _key(pd.read_parquet(p, columns=["cusip", "date", "ret_vw", "tret"])).set_index(["cusip", "date"]).sort_index()


@pytest.fixture(scope="module")
def sample(panel):
    w = pd.read_parquet(DATA / "monthly_window_chars.parquet", columns=["cusip", "date", "mom6_m", "bond_vol_m",
                                                                         "bond_skew_m", "var_m"])
    w = _key(w)
    w = w[(w.date >= "2003-08-01") & (w.date <= "2020-09-30")]
    return w.sample(n=N_SAMPLE, random_state=SEED).reset_index(drop=True)


def _hist(panel, cusip, lo, hi):
    """the bond's monthly rows with lo < date <= hi (calendar month ends)"""
    try:
        h = panel.loc[cusip]
    except KeyError:
        return panel.iloc[0:0].droplevel(0)
    return h[(h.index > lo) & (h.index <= hi)]


def _close(a, b, rel, absol=1e-12):
    """the panel's returns are float32, so a compounded value carries about 1e-7 of rounding"""
    return abs(a - b) <= rel * max(abs(b), 1e-12) + absol


def test_window_characteristics_use_only_the_allowed_months(panel, sample):
    bad = []
    for _, r in sample.iterrows():
        d = r["date"]
        # row 12: months t-5 .. t-1, all five with ret_vw present
        m = _hist(panel, r["cusip"], d - pd.offsets.MonthEnd(6), d - pd.offsets.MonthEnd(1)).dropna(subset=["ret_vw"])
        exp = float(m["ret_vw"].sum()) if len(m) == 5 else np.nan      # summed
        if not (np.isnan(exp) and pd.isna(r["mom6_m"])) and not (pd.notna(r["mom6_m"]) and _close(r["mom6_m"], exp, 1e-5, 1e-6)):
            bad.append(("mom6_m", r["cusip"], d.date(), r["mom6_m"], exp))
        # rows 27, 24, 28: windows ending at t
        for c, k, f, tol in (("bond_vol_m", "vol", lambda x: float(np.std(x, ddof=1)), 1e-4),   # sample sd, 16 Oct
                             ("bond_skew_m", "skew", lambda x: float(((x - x.mean()) ** 3).mean()
                                                                    / ((x - x.mean()) ** 2).mean() ** 1.5), 1e-3),
                             ("var_m", "var", lambda x: float(np.sort(x)[1]), 1e-5)):
            h = _hist(panel, r["cusip"], d - pd.offsets.MonthEnd(WINDOWS[k]), d)
            x = ((h["ret_vw"] - h["tret"]) if c == "var_m" else h["ret_vw"]).dropna().to_numpy()
            exp = f(x) if len(x) >= MIN[k] else np.nan
            got = r[c]
            if np.isnan(exp) != pd.isna(got) or (pd.notna(got) and not _close(got, exp, tol)):
                bad.append((c, r["cusip"], d.date(), got, exp))
    assert not bad, f"{len(bad)} of {N_SAMPLE * 4} checks disagree ({sorted({b[0] for b in bad})}), first: {bad[:5]}"


def test_momentum_times_rating_is_the_same_month_product(sample):
    md = _key(pd.read_parquet(DATA / "momentum_derived.parquet", columns=["cusip", "date", "mom6_rat"]))
    fc = _key(pd.read_parquet(DATA / "fisd_chars.parquet", columns=["cusip", "date", "rating"]))
    x = sample[["cusip", "date", "mom6_m"]].merge(md, on=["cusip", "date"], how="left").merge(fc, on=["cusip", "date"], how="left")
    x = x.dropna(subset=["mom6_m", "rating", "mom6_rat"])
    assert len(x) > 50
    assert np.allclose(x["mom6_rat"], x["mom6_m"] * x["rating"], rtol=1e-6, atol=1e-12)


def test_vix_beta_uses_only_the_60_months_ending_at_t(panel, sample):
    import build_vix_beta as vb
    f = vb._factors()
    vx = _key(pd.read_parquet(DATA / "vix_beta.parquet"))
    cols = ["mktrf", "hml", "smb", "def_", "term", "dvix", "dvix_l1"]
    fk = f.dropna(subset=cols)
    s = sample.head(60).merge(vx, on=["cusip", "date"], how="left")
    bad, n = [], 0
    for _, r in s.iterrows():
        rows = fk.index[fk.index <= r["date"]][-WINDOWS["vix"]:]
        if len(rows) == 0 or rows[-1] != r["date"]:
            continue
        h = _hist(panel, r["cusip"], rows[0] - pd.offsets.MonthEnd(1), r["date"]).reindex(rows)
        for col, y in (("vix_beta", h["ret_vw"]), ("vix_beta_rx", h["ret_vw"] - h["tret"])):
            if col not in r.index:
                continue
            ok = y.notna().to_numpy()
            if ok.sum() < MIN["vix"]:
                exp = np.nan
            else:
                X = np.column_stack([np.ones(ok.sum()), fk.loc[rows[ok], cols].to_numpy(float)])
                b = np.linalg.pinv(X.T @ X) @ X.T @ y.to_numpy()[ok]
                exp = float(b[6] + b[7])
            got = r[col]
            n += 1
            if np.isnan(exp) != pd.isna(got) or (pd.notna(got) and not _close(got, exp, 1e-6)):
                bad.append((col, r["cusip"], r["date"].date(), got, exp))
    assert n > 40
    assert not bad, f"{len(bad)} of {n} VIX checks disagree, first: {bad[:5]}"
