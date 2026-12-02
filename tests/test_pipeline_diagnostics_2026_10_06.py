"""
Tests for two bid-ask bounce diagnostics of reference_pipeline/pipeline.py.
Unit tests on small synthetic frames, plus pipeline.main run on
a small synthetic panel (no project data files are read).

  1. --microstructure unadjusted_end (results suffix _mmnend): the unadjusted
     signals of unadjusted_bgn with the month-end return ret_vw kept, the
     pairing OSBAP warn against. Both unadjusted modes share
     substitute_unadjusted_microstructure; only the return differs.
  2. --return-price bid (results suffix _retbid): ret_vw replaced by OSBAP's
     bid-side month-end return ret_bid (returns_alt_2025.parquet), matched by
     cusip and calendar month; tret and the signals kept.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "reference_pipeline"))

from reference_pipeline import pipeline as P  # noqa: E402

SIGNALS = ["oas", "spread_dur", "cs", "md_dur", "mom6_spread", "spread_to_d2d"]


# ---------------------------------------------------------------- helpers
def _tiny_panel():
    """Same shape as the 5 Oct tests: bond A has seven months, bond B two
    (B's first month has no mmn row; its second has md_dur zero). One extra
    column, other_char, must never change."""
    dates = list(pd.date_range("2010-01-31", periods=7, freq="ME"))
    rows = []
    for k, d in enumerate(dates):
        rows.append({"cusip": "A", "date": d, "oas": 0.010 + 0.001 * k, "spread_dur": 5.0,
                     "cs": 0.012 + 0.001 * k, "md_dur": 5.0, "ret_vw": 0.01, "ret_vw_bgn": 0.008,
                     "d2d": 3.0, "mom6_spread": np.nan, "spread_to_d2d": np.nan, "tret": 0.001,
                     "other_char": float(k)})
    rows.append({"cusip": "B", "date": dates[0], "oas": 0.02, "spread_dur": 4.0, "cs": 0.02,
                 "md_dur": 4.0, "ret_vw": 0.02, "ret_vw_bgn": np.nan, "d2d": 2.0,
                 "mom6_spread": np.nan, "spread_to_d2d": np.nan, "tret": 0.002, "other_char": 9.0})
    rows.append({"cusip": "B", "date": dates[1], "oas": 0.02, "spread_dur": 4.0, "cs": 0.02,
                 "md_dur": 0.0, "ret_vw": 0.02, "ret_vw_bgn": 0.019, "d2d": 2.0,
                 "mom6_spread": np.nan, "spread_to_d2d": np.nan, "tret": 0.002, "other_char": 8.0})
    df = pd.DataFrame(rows)
    df["cusip"] = df["cusip"].astype("string")
    mmn = pd.DataFrame({
        "cusip": ["A"] * 7 + ["B"],
        "date": dates + [dates[1]],
        "cs_mmn": [0.012 + 0.001 * k + 0.002 for k in range(7)] + [0.025],
        "md_dur_mmn": [5.5] * 7 + [4.2],
    })
    return df, mmn


def _bid_panel():
    """Five bond-months. The bid file: keys written with lower case, padding
    and a mid-month timestamp (must still match by calendar month); one row
    absent, one NaN, one inf; one bond-month with ret_vw missing but a bid
    return present."""
    df = pd.DataFrame({
        "cusip": pd.array(["AAA", "AAA", "BBB", "BBB", "CCC"], dtype="string"),
        "date": pd.to_datetime(["2010-01-31", "2010-02-28", "2010-01-31", "2010-02-28",
                                "2010-01-31"]),
        "ret_vw": [0.010, 0.020, 0.030, np.nan, 0.050],
        "tret": [0.001, 0.002, 0.003, 0.004, 0.005],
        "oas": [0.01, 0.02, 0.03, 0.04, 0.05],
        "spread_dur": [5.0, 5.0, 4.0, 4.0, 3.0],
    })
    alt = pd.DataFrame({
        "cusip": [" aaa", "AAA", "BBB", "BBB "],
        "date": pd.to_datetime(["2010-01-15", "2010-02-28", "2010-01-31", "2010-02-28"]),
        "ret_bid": np.array([0.011, np.nan, np.inf, 0.044], dtype="float32"),
    })                     # CCC has no row
    return df, alt


# ---------------------------------------------------------------- mode table
def test_modes_and_return_map():
    assert P.MICROSTRUCTURE == ("adjusted", "unadjusted_bgn", "unadjusted_end")
    assert P.MICROSTRUCTURE_RETURN == {"unadjusted_bgn": "ret_vw_bgn", "unadjusted_end": "ret_vw"}
    assert P.RETURN_PRICES == ("vw", "bid", "bgn")       # bgn: the month-begin return
    assert P.RETURNS_ALT_PATH.name == "returns_alt_2025.parquet"


# ---------------------------------------------------------------- unadjusted_end
def test_unadjusted_end_same_signals_as_bgn_but_keeps_ret_vw():
    df, mmn = _tiny_panel()
    bgn = P.substitute_unadjusted_microstructure(df.copy(), mmn, mode="unadjusted_bgn")
    end = P.substitute_unadjusted_microstructure(df.copy(), mmn, mode="unadjusted_end")
    for c in SIGNALS:                      # the shared substitution
        assert np.allclose(bgn[c].to_numpy(float), end[c].to_numpy(float), equal_nan=True), c
    # the signals did change (oas + 0.002 on bond A)
    assert np.allclose(end.loc[end["cusip"] == "A", "oas"], [0.012 + 0.001 * k for k in range(7)])
    # the return: month-end kept under end, month-begin under bgn
    assert np.allclose(end["ret_vw"].to_numpy(float), df["ret_vw"].to_numpy(float), equal_nan=True)
    assert np.allclose(bgn["ret_vw"].to_numpy(float), df["ret_vw_bgn"].to_numpy(float), equal_nan=True)
    # untouched columns
    for c in ("tret", "other_char", "d2d", "ret_vw_bgn", "cusip", "date"):
        assert end[c].equals(df[c]), c


def test_unadjusted_end_missing_values():
    """Bond B month 1 has no mmn row: unadjusted oas and duration missing, but
    under unadjusted_end the return is still there (only the signals fall out).
    Bond B month 2 has md_dur zero: duration missing."""
    df, mmn = _tiny_panel()
    end = P.substitute_unadjusted_microstructure(df.copy(), mmn, mode="unadjusted_end")
    b = end[end["cusip"] == "B"].reset_index(drop=True)
    assert np.isnan(b.loc[0, "oas"]) and np.isnan(b.loc[0, "spread_dur"]) and np.isnan(b.loc[0, "cs"])
    assert np.isclose(b.loc[0, "ret_vw"], 0.02)
    assert np.isclose(b.loc[1, "oas"], 0.025) and np.isnan(b.loc[1, "spread_dur"])


def test_unadjusted_end_does_not_need_ret_vw_bgn():
    """main() loads ret_vw_bgn only for unadjusted_bgn, so the end mode must
    work without the column; the bgn mode must not."""
    df, mmn = _tiny_panel()
    df = df.drop(columns=["ret_vw_bgn"])
    out = P.substitute_unadjusted_microstructure(df.copy(), mmn, mode="unadjusted_end")
    assert np.allclose(out["ret_vw"].to_numpy(float), df["ret_vw"].to_numpy(float))
    with pytest.raises(KeyError):
        P.substitute_unadjusted_microstructure(df.copy(), mmn, mode="unadjusted_bgn")


def test_unadjusted_default_mode_is_still_bgn_and_bad_mode_raises():
    df, mmn = _tiny_panel()
    out = P.substitute_unadjusted_microstructure(df.copy(), mmn)
    assert np.allclose(out["ret_vw"].to_numpy(float), df["ret_vw_bgn"].to_numpy(float), equal_nan=True)
    with pytest.raises(ValueError):
        P.substitute_unadjusted_microstructure(df.copy(), mmn, mode="adjusted")


# ---------------------------------------------------------------- bid return
def test_bid_return_substitution_by_hand(capsys):
    df, alt = _bid_panel()
    out = P.substitute_bid_return(df.copy(), alt)
    r = out["ret_vw"].to_numpy(float)
    assert np.isclose(r[0], np.float32(0.011))      # padded lower-case key, mid-month date
    assert np.isnan(r[1])                           # NaN bid return
    assert np.isnan(r[2])                           # inf becomes missing
    assert np.isclose(r[3], np.float32(0.044))      # gained: ret_vw was missing
    assert np.isnan(r[4])                           # no row in the bid file
    for c in ("tret", "oas", "spread_dur", "cusip", "date"):
        assert out[c].equals(df[c]), c
    txt = capsys.readouterr().out
    # ret_vw on 4 rows, bid on 2, fall out 3 (rows 1, 2, 4), gained 1 (row 3)
    assert "with ret_vw 4, with a bid return 2, fall out (ret_vw only) 3, gained (bid only) 1" in txt


def test_bid_return_window_counts(capsys):
    df, alt = _bid_panel()
    P.substitute_bid_return(df.copy(), alt, ("2010-02-01", "2010-02-28"))
    txt = capsys.readouterr().out
    assert "rows dated in the window: 2 bond-months; with ret_vw 1, with a bid return 1, " \
           "fall out (ret_vw only) 1, gained (bid only) 1" in txt


def test_bid_return_rejects_duplicate_keys():
    df, alt = _bid_panel()
    alt = pd.concat([alt, alt.iloc[[1]]], ignore_index=True)
    with pytest.raises(SystemExit):
        P.substitute_bid_return(df.copy(), alt)


# ---------------------------------------------------------------- wiring
def test_flags_and_suffixes_are_wired():
    src = (ROOT / "reference_pipeline" / "pipeline.py").read_text(encoding="utf-8")
    assert '("_mmnend" if microstructure == "unadjusted_end" else "")' in src
    assert '("_retbid" if return_price == "bid" else "")' in src
    assert '"--return-price", choices=list(RETURN_PRICES), default="vw"' in src
    assert "return_price=args.return_price" in src
    assert "mode=microstructure" in src
    assert chr(0x2014) not in src and chr(0x2013) not in src   # no em or en dashes


# ---------------------------------------------------------------- synthetic main()
CH = ["c1", "c2", "c3"]


def _write_synthetic(root: Path, seed: int = 5, n_bonds: int = 60, n_months: int = 40):
    """An OSBAP-shaped panel, an mmn file and a returns_alt file. About a
    quarter of the bid returns are missing."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2004-01-31", periods=n_months, freq="ME")
    cus = [f"SYN{i:05d}X" for i in range(n_bonds)]
    df = pd.DataFrame({"cusip": np.repeat(cus, n_months), "date": np.tile(dates, n_bonds)})
    for c in CH:
        df[c] = rng.standard_normal(len(df))
    n = len(df)
    df["tret"] = 0.001
    df["ret_vw"] = 0.01 * rng.standard_normal(n) + 0.001
    df["ret_vw_bgn"] = 0.01 * rng.standard_normal(n)
    df["country"] = "USA"
    df["ret_type"] = "standard"
    df["spread_dur"] = 5.0
    df["oas"] = 0.01
    df["md_dur"] = 5.0
    df["cs"] = 0.01
    (root / "results").mkdir(parents=True, exist_ok=True)
    df.to_parquet(root / "panel.parquet", index=False)
    mmn = df[["cusip", "date"]].assign(cs_mmn=0.012, md_dur_mmn=5.5)
    mmn.to_parquet(root / "mmn.parquet", index=False)
    alt = df[["cusip", "date"]].assign(
        ret_bid=(0.01 * rng.standard_normal(n)).astype("float32"))
    alt.loc[rng.random(n) < 0.25, "ret_bid"] = np.nan
    alt.to_parquet(root / "alt.parquet", index=False)
    return df, alt


def _run(monkeypatch, root: Path, **kw):
    monkeypatch.setattr(P, "DATA_PATH", root / "panel.parquet")
    monkeypatch.setattr(P, "MMN_PATH", root / "mmn.parquet")
    monkeypatch.setattr(P, "RETURNS_ALT_PATH", root / "alt.parquet")
    monkeypatch.setattr(P, "PROJECT_ROOT", root)
    monkeypatch.setattr(P, "CHARS", list(CH))
    monkeypatch.setattr(P, "CHAR_LAGS", {c: 1 for c in CH})
    monkeypatch.setattr(P, "CHAR_FILES", {})
    monkeypatch.setattr(P, "BASE_PANEL_CHARS", list(CH) + ["spread_dur", "oas"])
    monkeypatch.setattr(P, "K", 1)
    monkeypatch.setattr(P, "N_INIT", 24)
    monkeypatch.setattr(P, "RUN_BOOTSTRAP", False)
    P.main(fast=True, window="full", dump_prepared=True, **{"universe": "all", **kw})   # no FISD files
    files = sorted((root / "results").glob("reference_run_fast*.json"))
    assert len(files) == 1, files
    res = json.loads(files[0].read_text())
    prep = pd.read_parquet(files[0].with_name(files[0].stem + "_prepared_panel.parquet"))
    for f in (root / "results").iterdir():          # one run per directory state
        f.unlink()
    return files[0].name, res, prep


def _keyed(prep: pd.DataFrame, raw: pd.DataFrame, col: str) -> np.ndarray:
    k = prep[["cusip", "date"]].copy()
    k["cusip"] = k["cusip"].astype(str)
    r = raw[["cusip", "date", col]].copy()
    r["cusip"] = r["cusip"].astype(str)
    r["date"] = pd.to_datetime(r["date"]) + pd.offsets.MonthEnd(0)
    m = k.merge(r, on=["cusip", "date"], how="left")
    assert len(m) == len(prep)
    return m[col].to_numpy(float)


def test_main_return_price_bid(monkeypatch, tmp_path):
    pytest.importorskip("ipca")
    raw, alt = _write_synthetic(tmp_path)
    name, res, prep = _run(monkeypatch, tmp_path, return_price="bid")
    assert name.endswith("_retbid.json") and res["return_price"] == "bid"
    assert res["microstructure"] == "adjusted"
    # the return main() priced is the bid return less the unchanged hedge
    bid = _keyed(prep, alt, "ret_bid")
    assert np.isfinite(bid).all()                   # bond-months without a bid return fell out
    assert np.allclose(prep["r_exc"].to_numpy(float), bid - 0.001, atol=1e-6)
    name_vw, res_vw, prep_vw = _run(monkeypatch, tmp_path)
    assert name_vw.startswith("reference_run_fast") and res_vw["return_price"] == "vw"   # universe-suffixed
    assert len(prep) < len(prep_vw)
    assert np.allclose(prep_vw["r_exc"].to_numpy(float), _keyed(prep_vw, raw, "ret_vw") - 0.001)


def test_main_unadjusted_end_and_bgn_share_signals(monkeypatch, tmp_path):
    pytest.importorskip("ipca")
    raw, _ = _write_synthetic(tmp_path, seed=6)
    name_e, res_e, prep_e = _run(monkeypatch, tmp_path, microstructure="unadjusted_end")
    name_b, res_b, prep_b = _run(monkeypatch, tmp_path, microstructure="unadjusted_bgn")
    assert name_e.endswith("_mmnend.json") and res_e["microstructure"] == "unadjusted_end"
    assert name_b.endswith("_mmnbgn.json")
    # same unadjusted signals: oas + (cs_mmn - cs) = 0.012, spread_dur 5 x 5.5 / 5
    assert np.allclose(prep_e["oas"].to_numpy(float), 0.012)
    assert np.allclose(prep_e["spread_dur"].to_numpy(float), 5.5)
    assert np.allclose(prep_b["oas"].to_numpy(float), 0.012)
    # different returns: month-end under end, month-begin under bgn
    assert np.allclose(prep_e["r_exc"].to_numpy(float), _keyed(prep_e, raw, "ret_vw") - 0.001)
    assert np.allclose(prep_b["r_exc"].to_numpy(float), _keyed(prep_b, raw, "ret_vw_bgn") - 0.001)


def test_main_rejects_bid_with_unadjusted_bgn(monkeypatch, tmp_path):
    with pytest.raises(SystemExit):
        P.main(fast=True, window="full", microstructure="unadjusted_bgn", return_price="bid")
    with pytest.raises(SystemExit):
        P.main(fast=True, window="full", return_price="ask")
