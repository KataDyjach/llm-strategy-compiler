"""
Oracle 2's rows 12 and 29 on Kelly and Pruitt's clipped credit excess return rx_w005 (data/kp2022_chars.parquet, the
return their file calls retexcwins).

  (jf_mom6, jf_bond_vol, jf_bond_skew and jf_var are COMPARISON columns; Oracle 2's rows 12, 24, 27, 28 take
  build_kp2022_chars.py's calendar columns. jf_vix_beta is the primary.)
  jf_mom6      COMPARISON column for row 12, Mom. 6m: the SUM of rx_w005 over the bond's six most recent ROWS of main_panel_2025.parquet up to and
               including month t, all six with a return (a row without a return makes it missing; skipping such rows would
               give 7,011 values their file lacks: data/_build/kp2022_rowset_check_2026-10-18.log), as their file: their mom6 equals the six-row sum of retexcwins on all 422,655 rows that
               carry it, including the 144 rows whose six rows span a gap, where a calendar rule gives nothing
               (data/_build/kp2022_mom_gaps_2026-10-18b.log, kp2022_file_recheck_2026-10-15.log lines 6 and 7). Oracle 2
               uses mom6_kp_w005, six CALENDAR months (build_kp2022_chars.py).
  jf_vix_beta  row 29, VIX beta on the clipped credit excess return, over 60 months with a minimum of 12, with all of KPP's
               factors: KPP's regression (Mkt-RF, HML, SMB, DEF, TERM, VIX, lagged VIX; build_vix_beta.py's factors and
               rolling OLS, 60 months, the minimum of minobs.py) on rx_w005 in place of the total return.
  jf_bond_vol, jf_bond_skew, jf_var  COMPARISON columns for rows 27, 24, 28: sd (ddof 1), population skewness and MATLAB
               quantile(x, 0.05) of rx_w005 over the bond's 36 most recent ROWS of main_panel_2025.parquet, at least 12
               returns (build_kp2022_chars.window_stats), as their file: equal on all 378,463 rows that carry volatility,
               skew and VaR, against 374,661 for 36 calendar months (data/_build/kp2022_window_rows_check_2026-10-18.log).
               Oracle 2 takes the calendar columns of build_kp2022_chars.py.
Dated t; pipeline.py lags them one month like every row (Oracle 2 only).

Run:  python3 reference_pipeline/build_o2_returns.py
Out:  data/o2_returns.parquet (cusip, date, jf_mom6, jf_vix_beta, jf_bond_vol, jf_bond_skew, jf_var)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_kp2022_chars import window_stats  # noqa: E402
from build_vix_beta import MIN_OBS, WIN, _factors, _roll_sum_of_two  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "data"
OUT = DATA / "o2_returns.parquet"
MOM_ROWS = 6                     # their mom6: six observations, t-5..t of the bond's own rows, all present


def rows_sum(x: np.ndarray, grp: np.ndarray, n: int) -> np.ndarray:
    """The sum of x over the n most recent rows of the same group INCLUDING the row itself, missing until the group has
    n rows. x and grp in row order, each group contiguous (cumulative sums: c[i+1] - c[i+1-n])."""
    x = np.asarray(x, dtype=np.float64)
    c = np.concatenate([[0.0], np.cumsum(x)])
    i = np.arange(len(x))
    start = np.r_[0, np.flatnonzero(np.diff(grp)) + 1]
    pos = i - np.repeat(start, np.diff(np.r_[start, len(x)]))
    out = np.full(len(x), np.nan)
    ok = pos >= n - 1
    out[ok] = c[i[ok] + 1] - c[i[ok] + 1 - n]
    return out


def rows_sum_complete(x: np.ndarray, grp: np.ndarray, n: int) -> np.ndarray:
    """The sum of x over the n most recent rows of the same group including the row itself, missing unless the group has n
    rows there and none of them is missing (their mom6). x and grp in row order, each group contiguous."""
    x = np.asarray(x, dtype=np.float64)
    bad = np.isnan(x)
    out = rows_sum(np.where(bad, 0.0, x), grp, n)
    nbad = rows_sum(bad.astype(np.float64), grp, n)
    out[~(nbad == 0)] = np.nan
    return out


def panel_row_stats(code: np.ndarray, pos: np.ndarray, x: np.ndarray):
    """build_kp2022_chars.window_stats over each bond's ROW positions (pos = 0, 1, ... within the bond): the 36 most recent
    rows, at least 12 returns. Returns sd, skew, q aligned with the input rows."""
    nb, npos = int(code.max()) + 1, int(pos.max()) + 1
    A = np.zeros((nb, npos))
    V = np.zeros((nb, npos), dtype=bool)
    ok = ~np.isnan(x)
    A[code[ok], pos[ok]] = x[ok]
    V[code[ok], pos[ok]] = True
    sd, sk, q = window_stats(A, V)
    return sd[code, pos], sk[code, pos], q[code, pos]


def main() -> None:
    k = pd.read_parquet(DATA / "kp2022_chars.parquet", columns=["cusip", "date", "rx_w005", "mom6_kp_w005"])
    k["cusip"] = k["cusip"].astype("string").str.strip().str.upper()
    k["date"] = (pd.to_datetime(k["date"]) + pd.offsets.MonthEnd(0)).dt.normalize()
    assert not k.duplicated(["cusip", "date"]).any()
    r = k.dropna(subset=["rx_w005"]).sort_values(["cusip", "date"]).reset_index(drop=True)
    # their rows are the panel's rows: main_panel_2025.parquet, a row without a return counting as a row
    pnl = pd.read_parquet(DATA / "main_panel_2025.parquet", columns=["cusip", "date"])
    pnl["cusip"] = pnl["cusip"].astype("string").str.strip().str.upper()
    pnl["date"] = (pd.to_datetime(pnl["date"]) + pd.offsets.MonthEnd(0)).dt.normalize()
    pnl = pnl.drop_duplicates(["cusip", "date"])
    pnl = pnl.merge(k[["cusip", "date", "rx_w005"]], on=["cusip", "date"], how="outer")
    pnl = pnl.sort_values(["cusip", "date"]).reset_index(drop=True)
    pc = pd.factorize(pnl["cusip"])[0]
    pnl["jf_mom6"] = rows_sum_complete(pnl["rx_w005"].to_numpy(), pc, MOM_ROWS)
    sd, sk, q = panel_row_stats(pc, pnl.groupby("cusip").cumcount().to_numpy(), pnl["rx_w005"].to_numpy(float))
    pnl["jf_bond_vol"], pnl["jf_bond_skew"], pnl["jf_var"] = sd, sk, q
    print(f"panel rows {len(pnl):,}, of which without a return {int(pnl.rx_w005.isna().sum()):,}")
    r = r.merge(pnl[["cusip", "date", "jf_mom6", "jf_bond_vol", "jf_bond_skew", "jf_var"]], on=["cusip", "date"], how="left")
    both = r.jf_mom6.notna() & r.mom6_kp_w005.notna()
    print(f"row 12: rows with a return {len(r):,}; jf_mom6 present {int(r.jf_mom6.notna().sum()):,}, the calendar version "
          f"{int(r.mom6_kp_w005.notna().sum()):,}; equal where both (1e-6, the calendar column is float32): "
          f"{100 * (np.abs(r.jf_mom6[both] - r.mom6_kp_w005[both]) <= 1e-6).mean():.4f}% of {int(both.sum()):,}")
    f = _factors()
    cols7 = ["mktrf", "hml", "smb", "def_", "term", "dvix", "dvix_l1"]
    wide = r.pivot_table(index="date", columns="cusip", values="rx_w005", aggfunc="first")
    fk = f.dropna(subset=cols7)
    wide = wide.reindex(fk.index.intersection(wide.index))
    B = _roll_sum_of_two(wide.to_numpy(float), fk.loc[wide.index, cols7].to_numpy(float), 5, 6)
    vb = pd.DataFrame(B, index=wide.index, columns=wide.columns).stack().rename("jf_vix_beta").reset_index()
    vb.columns = ["date", "cusip", "jf_vix_beta"]
    print(f"row 29: window {WIN} months, minimum {MIN_OBS}; values {len(vb):,}")
    out = k[["cusip", "date"]].merge(r[["cusip", "date", "jf_mom6", "jf_bond_vol", "jf_bond_skew", "jf_var"]],
                                     on=["cusip", "date"], how="left") \
                              .merge(vb, on=["cusip", "date"], how="left")
    assert len(out) == len(k) and not out.duplicated(["cusip", "date"]).any()
    out.to_parquet(OUT, index=False, compression="zstd")
    w = out[(out.date >= "2003-08-01") & (out.date <= "2020-09-30")]
    print(f"wrote {OUT}: {len(out):,} rows; window coverage jf_mom6 {100 * w.jf_mom6.notna().mean():.2f}%, "
          f"jf_vix_beta {100 * w.jf_vix_beta.notna().mean():.2f}%, jf_bond_vol {100 * w.jf_bond_vol.notna().mean():.2f}%")


if __name__ == "__main__":
    main()
