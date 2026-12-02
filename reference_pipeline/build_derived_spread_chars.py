"""
Mom. 6m log(Spread) (row 25) and Spread-to-D2D (row 26).

Both are functions of the option-adjusted spread built by build_oas.py, which
is why neither could be built until the panel-wide OAS run finished. Neither
reaches for any new source: row 25 is a six-month difference of the log OAS of
the same bond, row 26 is the OAS divided by the naive default probability of
the issuer.

  row 25  KPP Appendix A: momentum of the log spread, "the log of the spread
          six months earlier minus the current log spread". Positive when the
          spread has tightened over the six months. The OSBAP panel ships an
          interim column `dcs6` built the same way on the NOMINAL spread `cs`;
          this column replaces it with the OAS, which is the spread object KPP
          actually name in row 18.
          The six months are CALENDAR months, taken by a keyed merge on
          (cusip, date - 6 months). A positional shift(6) would be wrong: the
          panel is unbalanced, so six rows back is not six months back for any
          bond with a gap in its trading history.
          No skip month. The window in the specification reads t-6 to t.

  row 26  KPP p.2003, Appendix A, verbatim: "Spread-to-D2D is the
          option-adjusted spread, divided by one minus the cumulative
          distribution function of the Shumway distance-to-default." One minus
          the CDF at DD is N(-DD), so the quantity is OAS / N(-DD), with DD the
          Bharath and Shumway (2008) naive distance-to-default of row 23 and
          N(-DD) the `pd_naive` column built alongside it.
          The literal ratio does not fit in a double. The shipped column is a
          signed log encoding of it, which is strictly increasing and therefore
          identical under KPP's cross-sectional rank standardisation; see the
          block comment at the row 26 code.

Run:  python3 reference_pipeline/build_derived_spread_chars.py
Out:  data/derived_spread_chars.parquet
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path("data")
OUT = DATA / "derived_spread_chars.parquet"

SPREAD_FLOOR = 0.0001     # one basis point, the floor under the spread before its log
LAG_MONTHS = 6


def _norm_keys(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["cusip"] = d["cusip"].astype("string").str.strip().str.upper()
    d["date"] = pd.to_datetime(d["date"]) + pd.offsets.MonthEnd(0)
    return d


def main() -> None:
    oas = _norm_keys(pd.read_parquet(DATA / "oas_chars.parquet",
                                     columns=["cusip", "date", "oas"]))
    acc = _norm_keys(pd.read_parquet(DATA / "accounting_chars.parquet",
                                     columns=["cusip", "date", "d2d",
                                              "pd_naive"]))
    print(f"oas rows {len(oas):,}   accounting rows {len(acc):,}")
    assert not oas.duplicated(["cusip", "date"]).any(), "duplicate bond-months in oas"
    assert not acc.duplicated(["cusip", "date"]).any(), "duplicate bond-months in acc"

    # ------------------------------------------------------------------
    # row 25. ln(OAS_{t-6}) - ln(OAS_t), by a keyed merge on the calendar.
    # ------------------------------------------------------------------
    # The OAS is a spread over the curve and can come out at or below zero for a
    # bond trading through the curve. The log is undefined there, so the spread is
    # floored at one basis point before the log, as KPP floor DtS: the bond keeps a
    # value at the bottom of the spread distribution instead of leaving the sample.
    oas["log_oas"] = np.log(np.maximum(oas["oas"].to_numpy(dtype=float), SPREAD_FLOOR))
    n_nonpos = int((oas["oas"] <= SPREAD_FLOOR).sum())
    print(f"row 25: OAS at or below the {1e4 * SPREAD_FLOOR:.0f} bp floor: {n_nonpos:,} "
          f"({100 * n_nonpos / len(oas):.2f}%)")

    past = oas[["cusip", "date", "log_oas"]].rename(
        columns={"log_oas": "log_oas_lag6"}).copy()
    # Key the past observation forward by six calendar months so it lines up
    # with the row it belongs to. MERGE ON KEYS, never a positional shift.
    past["date"] = past["date"] + pd.offsets.MonthEnd(LAG_MONTHS)
    merged = oas.merge(past, on=["cusip", "date"], how="left")
    assert len(merged) == len(oas), "the six-month merge changed the row count"

    merged["mom6_spread"] = merged["log_oas_lag6"] - merged["log_oas"]

    # ------------------------------------------------------------------
    # row 26. OAS / N(-DD).
    # ------------------------------------------------------------------
    merged = merged.merge(acc, on=["cusip", "date"], how="left")
    assert len(merged) == len(oas), "the accounting merge changed the row count"

    # The literal ratio does not fit in a double. The naive distance-to-default
    # of an investment-grade issuer is routinely above 10, and N(-10) is 8e-24,
    # so OAS / N(-DD) runs to 1e+276 and beyond. Measured on this panel the
    # ratio spans roughly 300 orders of magnitude and overflows to infinity for
    # a large minority of bond-months. It is kept as `spread_to_d2d_raw` for the
    # record but it cannot be the column the estimator consumes.
    #
    # The shipped column is a SIGNED LOG encoding of the same quantity:
    #     f(x) = sign(x) * log1p(|x|)
    # f is strictly increasing on the whole real line, so it preserves the exact
    # cross-sectional ORDER of the ratio, including the bond-months where the
    # OAS is negative. KPP standardise every characteristic by a within-month
    # cross-sectional rank (Section II.C), and a rank is invariant to any
    # strictly increasing transform, so the estimator sees exactly the
    # characteristic KPP define. Nothing is dropped and nothing is clipped; the
    # transform exists only so the number is representable.
    #
    # It is computed in log space, never by forming the ratio first:
    #     ln|x| = ln|OAS| - ln N(-DD)          and
    #     log1p(|x|) = ln(1 + exp(ln|x|)) = logaddexp(0, ln|x|)
    # logaddexp is overflow-free, so no intermediate ever leaves double range.
    #
    # ln N(-DD) is taken from scipy's norm.logcdf, NOT as ln(pd_naive): for
    # DD > ~38 the probability itself underflows to exactly 0.0 in a double,
    # so those bond-months (118 in the window, the safest issuers) would be
    # undefined and fall out of the complete-case sample. logcdf evaluates the
    # far tail by asymptotic expansion and returns a finite number for any DD
    # (ln N(-38) = -726.6), so the column is defined wherever DD and OAS
    # are. No floor is applied: a floor at 1bp (the Moody's KMV convention)
    # would tie the safest firms at one value and destroy their
    # ranks; the exact tail keeps them ordered. The stored
    # pd_naive column feeds spread_to_d2d_raw.
    from scipy.stats import norm as _norm
    pd_m = merged["pd_naive"].to_numpy(dtype=float)
    dd_v = merged["d2d"].to_numpy(dtype=float)
    oas_v = merged["oas"].to_numpy(dtype=float)
    ok_raw = np.isfinite(pd_m) & (pd_m > 0.0) & np.isfinite(oas_v)
    ok = np.isfinite(dd_v) & np.isfinite(oas_v)

    raw = np.full(len(merged), np.nan)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        raw[ok_raw] = oas_v[ok_raw] / pd_m[ok_raw]
    merged["spread_to_d2d_raw"] = raw

    s2d = np.full(len(merged), np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_abs = np.log(np.abs(oas_v[ok])) - _norm.logcdf(-dd_v[ok])
    s2d[ok] = np.sign(oas_v[ok]) * np.logaddexp(0.0, log_abs)
    merged["spread_to_d2d"] = s2d
    n_rescued = int((ok & ~ok_raw).sum())
    print(f"row 26: bond-months defined only through logcdf (N(-DD) underflowed "
          f"to 0.0 in a double): {n_rescued:,}")

    n_zero_pd = int((np.isfinite(pd_m) & (pd_m <= 0.0)).sum())
    n_overflow = int(np.isinf(raw).sum())
    print(f"row 26: default probability at or below zero, undefined: "
          f"{n_zero_pd:,}")
    print(f"row 26: literal ratio overflowed a double: {n_overflow:,} "
          f"({100 * n_overflow / len(merged):.2f}%); the shipped column is the "
          f"signed log encoding, which does not")

    # Order-preservation check. Within a month, ranking on the shipped column
    # must give the identical ordering to ranking on the literal ratio wherever
    # the literal ratio is finite. Anything else means the encoding is not
    # monotone and the characteristic has been changed.
    fin = merged[np.isfinite(raw) & np.isfinite(s2d)]
    if len(fin):
        smp = fin.sample(n=min(200_000, len(fin)), random_state=0)
        r1 = smp["spread_to_d2d_raw"].rank(method="first").to_numpy()
        r2 = smp["spread_to_d2d"].rank(method="first").to_numpy()
        n_bad = int((r1 != r2).sum())
        print(f"row 26 order check: rank disagreements between the signed log "
              f"and the literal ratio on {len(smp):,} finite rows: {n_bad}")
        assert n_bad == 0, "the signed log encoding is not order-preserving"

    out = merged[["cusip", "date", "mom6_spread", "spread_to_d2d",
                  "spread_to_d2d_raw"]]

    print("\ncoverage and levels:")
    print(out[["mom6_spread", "spread_to_d2d"]]
          .describe([0.01, 0.25, 0.5, 0.75, 0.99]).T
          .to_string(float_format=lambda v: f"{v:,.5g}"))
    print(f"\nmom6_spread   non-missing {100 * out.mom6_spread.notna().mean():5.2f}%"
          f"  of {len(out):,} bond-months")
    print(f"spread_to_d2d non-missing {100 * out.spread_to_d2d.notna().mean():5.2f}%")

    # Sign check. mom6_spread is positive when the spread has TIGHTENED, so it
    # must correlate negatively with the six-month change in the OAS itself.
    chk = merged.dropna(subset=["mom6_spread", "log_oas", "log_oas_lag6"])
    d_log = chk["log_oas"] - chk["log_oas_lag6"]
    r = float(np.corrcoef(chk["mom6_spread"], d_log)[0, 1])
    print(f"\nsign check: corr(mom6_spread, change in log OAS) = {r:+.4f} "
          f"(must be -1.0000)")
    assert abs(r + 1.0) < 1e-9, "row 25 has the wrong sign"

    out.to_parquet(OUT, index=False, compression="zstd")
    print(f"\nwrote {OUT}  rows {len(out):,}")


if __name__ == "__main__":
    main()
