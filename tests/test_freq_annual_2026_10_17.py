"""Annual frequency for five accounting rows.

Rows 5 Debt-to-EBITDA (dte), 11 Firm total debt (firm_debt), 15 Book leverage (bk_lev), 16 Market leverage (mkt_lev)
and 19 Operating leverage (op_lev) take the ANNUAL items; the quarterly versions stay as comparison columns <col>_q.
Every test runs over all five rows, so a row cannot be switched in one place and missed in another:
  1. the switch: ACCOUNTING_FREQ is "annual" and FREQ_ROWS names exactly these five rows and their annual columns;
  2. the swap itself, _apply_freq, on a small frame, under both settings;
  3. the builder writes each primary, its annual column and its _q column;
  4. the resolution layer: each row's built column is in FREQ_ROWS and its spec says annual;
  5. a built file (the smoke build, or the full build once rebuilt): each primary equals its annual column on every
     bond-month, and its _q column holds the quarterly value.
The hand-computed annual formulas are in tests/test_characteristic_formulas.py (test_*_annual)."""
from __future__ import annotations
import json, re, sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reference_pipeline"))
import build_accounting_chars as B  # noqa: E402

ROWS = {"dte": ("Debt-to-EBITDA", "dte_annual"), "firm_debt": ("Firm total debt", "firm_debt_ann"),
        "bk_lev": ("Book leverage", "bk_lev_ann"), "mkt_lev": ("Market leverage", "mkt_lev_ann"),
        "op_lev": ("Operating leverage", "op_lev_ann")}
SRC = (ROOT / "reference_pipeline/build_accounting_chars.py").read_text()


def test_switch_is_annual_and_names_the_five_rows():
    assert B.ACCOUNTING_FREQ == "annual"
    assert B.FREQ_ROWS == {k: v[1] for k, v in ROWS.items()}


@pytest.mark.parametrize("col", list(ROWS))
def test_apply_freq_swaps_under_annual_and_keeps_under_quarterly(col):
    ann = ROWS[col][1]
    base = pd.DataFrame({c: [1.0, np.nan, 3.0] for c in B.FREQ_ROWS})
    for _c, a in B.FREQ_ROWS.items():
        base[a] = [10.0, 20.0, np.nan]
    out = B._apply_freq(base.copy(), "annual")
    pd.testing.assert_series_equal(out[col], base[ann], check_names=False)
    pd.testing.assert_series_equal(out[col + "_q"], base[col], check_names=False)
    out_q = B._apply_freq(base.copy(), "quarterly")
    pd.testing.assert_series_equal(out_q[col], base[col], check_names=False)
    pd.testing.assert_series_equal(out_q[col + "_q"], base[col], check_names=False)
    with pytest.raises(AssertionError):
        B._apply_freq(base.copy(), "monthly")


@pytest.mark.parametrize("col", list(ROWS))
def test_builder_assigns_and_writes_every_column(col):
    ann = ROWS[col][1]
    assert re.search(rf'link\["{ann}"\]\s*=', SRC), f"the annual column {ann} is no longer built"
    out0 = SRC.index('    cols = ["cusip", "date", "gvkey"')
    cols = SRC[out0:SRC.index("]\n", out0)]
    for c in (col, ann, col + "_q"):
        assert f'"{c}"' in cols, f"{c} is not written to the output file"
    i_swap = SRC.index("    link = _apply_freq(link)\n")
    assert SRC.index(f'link["{col}"] =') < i_swap, f"{col}: its quarterly value must be computed before the swap"
    after = SRC[i_swap:out0]
    assert not re.search(rf'link\["{col}"\]\s*=', after), f"{col} is overwritten after the swap"


@pytest.mark.parametrize("col", list(ROWS))
def test_ledger_row_is_annual(col):
    L = json.loads((ROOT / "reference_pipeline/strategy_resolution.json").read_text())
    r = L["characteristics"][ROWS[col][0]]
    assert r["build"]["built_column"] == col
    assert r["spec"]["frequency_and_lag"].startswith("annual"), r["spec"]["frequency_and_lag"]
    # the formulas themselves (each row's formula_as_implemented must be annual)
    qitems = re.compile(r"\b(dlttq|dlcq|oibdpq|saleq|seqq|ceqq|atq|ltq|cheq|invtq|mibq|pstkq|pstkrq)\b", re.I)
    for field in (r["spec"]["formula_wrds"], r["spec"]["formula"]):
        assert not qitems.search(field), f"{ROWS[col][0]}: a quarterly item in an annual formula: {qitems.search(field).group(0)}"


def test_no_builder_comment_calls_these_rows_quarterly_primaries():
    for pat in (r"row 5 \(dte\) is quarterly since", r"now uses Compustat's own quarterly oibdpq",
                r"the primary until 16 Oct 2026\n", r"# row 16 \(ruling of 16 Oct 2026: quarterly items"):
        assert not re.search(pat, SRC), pat


def _built_file():
    """The newest built file that already has the _q columns: the full build, else the smoke build."""
    for p in (ROOT / "data/accounting_chars.parquet", ROOT / "data/_build/accounting_chars_smoke.parquet"):
        if p.exists():
            import pyarrow.parquet as pq
            names = pq.ParquetFile(p).schema.names
            if all(c + "_q" in names for c in ROWS):
                return p
    return None


@pytest.mark.parametrize("col", list(ROWS))
def test_built_file_primary_is_the_annual_column(col):
    p = _built_file()
    if p is None:
        pytest.skip("no built file with the _q columns yet: run the chain (or ACCT_SMOKE=1) first")
    ann = ROWS[col][1]
    d = pd.read_parquet(p, columns=[col, ann, col + "_q"])
    same = (d[col] == d[ann]) | (d[col].isna() & d[ann].isna())
    assert same.all(), f"{p.name}: {col} differs from {ann} on {int((~same).sum())} bond-months"
    assert d[col + "_q"].notna().any(), f"{p.name}: {col}_q is empty"
    differ = (d[col + "_q"] != d[col]) & d[col + "_q"].notna() & d[col].notna()
    assert differ.any(), f"{p.name}: {col}_q never differs from {col}; the quarterly value was not kept"
