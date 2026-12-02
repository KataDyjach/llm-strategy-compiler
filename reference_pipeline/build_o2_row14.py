"""
Oracle 2, row 14 (Mom. 6m x ratings) as Kelly and Pruitt (2022) built it: SPREAD times RATING.

Oracle 2 implements Mom. 6m x ratings as Kelly and Pruitt (2022) do. Their posted file's column for KPP's 'Mom. 6m x ratings' (mom6xrtg, renamed
MOM_6M_INTERACTED_RATINGS in data/CorpBond_JF_public-1/JF2_pubdata.m) equals their spread times their numerical
rating on 100.0000% of 480,086 rows and their momentum times rating on 0.0000% of 422,649
(tools/kp2022_file_recheck_2026_10_15.py, data/_build/kp2022_file_recheck_2026-10-15.log). Oracle 2 rebuilds it on
our panel from the same two rows Oracle 2 already uses: row 18 (oas, oas_chars.parquet) times row 22 (rating,
fisd_chars.parquet), both dated t, so pipeline.py lags the product one month like every row.
Oracle 1 is unchanged: KPP's words, 'bond return momentum times the numerical rating'.

Row 26: Kelly and Pruitt's spr_to_d2d equals
spread / (0.05 + N(-D2D)) on 100.00% of their 451,257 rows (data/_build/kp2022_spr_to_d2d_firm_2026-10-15.log); built
here on our row 18 (oas) and Oracle 2's own row 23 (jf_d2d, o2_d2d_ind.parquet) as spr_d2d_kp; spr_d2d_kp_pit on
jf_d2d_pit for the comparison run with the debt known at the time.
Oracle 2's rows 14 and 26 are on Kelly and Pruitt's own spread recipe, jf_spr of
data/o2_bond.parquet (build_o2_bond.py), as spr_rat_o2, spr_d2d_kp_o2 and spr_d2d_kp_pit_o2; the columns on the OAS
(spr_rat, spr_d2d_kp, spr_d2d_kp_pit) are for the KP2022 comparison runs, which keep the OAS.
Run AFTER build_o2_d2d_ind.py and build_o2_bond.py.

Run:  python3 reference_pipeline/build_o2_row14.py
Out:  data/o2_row14.parquet  (cusip, date, spr_rat, spr_d2d_kp, spr_d2d_kp_pit, spr_rat_o2, spr_d2d_kp_o2, spr_d2d_kp_pit_o2)
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from scipy.stats import norm

DATA = Path(__file__).resolve().parents[1] / "data"
OUT = DATA / "o2_row14.parquet"


def main() -> None:
    o = pd.read_parquet(DATA / "oas_chars.parquet", columns=["cusip", "date", "oas"])
    r = pd.read_parquet(DATA / "fisd_chars.parquet", columns=["cusip", "date", "rating"])
    for d in (o, r):
        d["cusip"] = d["cusip"].astype("string").str.strip().str.upper()
        d["date"] = (pd.to_datetime(d["date"]) + pd.offsets.MonthEnd(0)).dt.normalize()
    assert not o.duplicated(["cusip", "date"]).any() and not r.duplicated(["cusip", "date"]).any()
    a = pd.read_parquet(DATA / "o2_d2d_ind.parquet", columns=["cusip", "date", "jf_d2d", "jf_d2d_pit"])
    a["cusip"] = a["cusip"].astype("string").str.strip().str.upper()
    a["date"] = (pd.to_datetime(a["date"]) + pd.offsets.MonthEnd(0)).dt.normalize()
    s = pd.read_parquet(DATA / "o2_bond.parquet", columns=["cusip", "date", "jf_spr"])
    s["cusip"] = s["cusip"].astype("string").str.strip().str.upper()
    s["date"] = (pd.to_datetime(s["date"]) + pd.offsets.MonthEnd(0)).dt.normalize()
    m = o.merge(r, on=["cusip", "date"], how="outer").merge(a, on=["cusip", "date"], how="left") \
         .merge(s, on=["cusip", "date"], how="outer")
    m["spr_rat"] = (m["oas"] * m["rating"]).astype("float64")
    m["spr_d2d_kp"] = (m["oas"] / (0.05 + norm.cdf(-m["jf_d2d"].to_numpy(dtype=float)))).astype("float64")
    m["spr_d2d_kp_pit"] = (m["oas"] / (0.05 + norm.cdf(-m["jf_d2d_pit"].to_numpy(dtype=float)))).astype("float64")
    # the same two constructions on Kelly and Pruitt's spread recipe
    m["spr_rat_o2"] = (m["jf_spr"] * m["rating"]).astype("float64")
    m["spr_d2d_kp_o2"] = (m["jf_spr"] / (0.05 + norm.cdf(-m["jf_d2d"].to_numpy(dtype=float)))).astype("float64")
    m["spr_d2d_kp_pit_o2"] = (m["jf_spr"] / (0.05 + norm.cdf(-m["jf_d2d_pit"].to_numpy(dtype=float)))).astype("float64")
    _c = ["spr_rat", "spr_d2d_kp", "spr_d2d_kp_pit", "spr_rat_o2", "spr_d2d_kp_o2", "spr_d2d_kp_pit_o2"]
    out = m[["cusip", "date"] + _c].dropna(subset=_c, how="all")
    out.to_parquet(OUT, index=False, compression="zstd")
    print(f"wrote {OUT}: rows {len(out):,} (oas rows {len(o):,}, rating rows {len(r):,}); "
          f"spr_rat median {out.spr_rat.median():.4f}; spr_d2d_kp present {100 * out.spr_d2d_kp.notna().mean():.2f}%")


if __name__ == "__main__":
    main()
