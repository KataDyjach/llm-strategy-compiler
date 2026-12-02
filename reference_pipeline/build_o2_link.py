"""
Oracle 2's bond-to-firm link, as Kelly and Pruitt's file.

For every bond in Kelly and Pruitt's file (data/kp2022_public/corp_jkp_mergedv2.csv), their PERMNO_permno, ONE permno per
bond for its whole life (none of their 8,767 bonds changes; data/_build/link_diff_kp2022_2026-10-18.log), in every month of
our panel; every other bond keeps our dated link (data/bond_firm_link.parquet). No listing guard on their permno: their
permno is outside its CRSP listing on 1,303 bond-months of their file, and those months then simply have no CRSP data, as
in their file.
gvkey: CCM's gvkey for the permno in the month, by the rule of build_bond_firm_link.py (lines 243-262): link types LC and
LU, primary markers P and C, the month inside the (permno, gvkey) pair's first LINKDT to last LINKENDDT, a tie broken by
Compustat's CUSIP6 equal to the security's monthly CUSIP6, else the lowest gvkey. Where CCM has no gvkey for their permno:
our link's gvkey if our permno is theirs that month, else none.
permco: the CRSP header's PERMCO of the permno.
Oracle 1 is unchanged (a link fixed over a bond's life carries later ownership back).

Run:  python3 reference_pipeline/build_o2_link.py
Out:  data/o2_link.parquet (cusip, date, permno, permco, gvkey, o2_source: 'theirs' or 'ours', gvkey_source)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_bond_firm_link import CCM_A, HEADER, _mkey, _mo, load_crsp_monthly  # noqa: E402

DATA = Path("data")
OUT = DATA / "o2_link.parquet"
KP = DATA / "kp2022_public" / "corp_jkp_mergedv2.csv"


def their_permno() -> pd.Series:
    k = pd.read_csv(KP, usecols=["cusip", "PERMNO_permno"], low_memory=False).dropna()
    k["cusip"] = k["cusip"].astype(str).str.strip().str.upper()
    n = k.groupby("cusip")["PERMNO_permno"].nunique()
    assert (n == 1).all(), f"bonds with more than one permno in their file: {int((n > 1).sum())}"
    return k.drop_duplicates("cusip").set_index("cusip")["PERMNO_permno"].astype("int64")


def ccm_gvkey(link: pd.DataFrame, cr: pd.DataFrame) -> tuple[pd.Series, int]:
    cc = pd.read_csv(CCM_A, usecols=["GVKEY", "LINKPRIM", "LINKTYPE", "LPERMNO", "LINKDT", "LINKENDDT", "cusip"],
                     dtype={"cusip": "string"})
    cc = cc[cc["LINKTYPE"].isin(["LC", "LU"]) & cc["LINKPRIM"].isin(["P", "C"])].dropna(subset=["LPERMNO"])
    cc["lo"] = _mo(pd.to_datetime(cc["LINKDT"], errors="coerce").fillna(pd.Timestamp("1900-01-01")))
    cc["hi"] = _mo(pd.to_datetime(cc["LINKENDDT"], errors="coerce").fillna(pd.Timestamp("2099-12-31")))
    cc["cc6"] = cc["cusip"].str.strip().str.upper().str[:6]
    cc = (cc.groupby(["LPERMNO", "GVKEY"], as_index=False).agg(lo=("lo", "min"), hi=("hi", "max"), cc6=("cc6", "first")))
    cc["LPERMNO"] = cc["LPERMNO"].astype("int64")
    chosen_c6 = pd.Series(cr["c6"].astype(object).fillna("").to_numpy(), index=_mkey(cr["PERMNO"], cr["mo"]))
    chosen_c6 = chosen_c6[~chosen_c6.index.duplicated()]
    hasp = link["permno"].notna()
    g = link.loc[hasp, ["permno", "mo"]].reset_index()
    g["pn"] = g["permno"].astype("int64")
    g = g.merge(cc, left_on="pn", right_on="LPERMNO", how="inner")
    g = g[(g["mo"] >= g["lo"]) & (g["mo"] <= g["hi"])]
    sec_c6 = pd.Series(_mkey(g["pn"], g["mo"])).map(chosen_c6).fillna("").to_numpy().astype(str)
    g["tie_cusip"] = (g["cc6"].astype(object).fillna("").to_numpy().astype(str) == sec_c6).astype(int)
    g = g.sort_values(["index", "tie_cusip", "GVKEY"], ascending=[True, False, True])
    n_tie = int(g.duplicated("index", keep=False).sum())
    g = g.drop_duplicates("index").set_index("index")
    out = pd.Series(np.nan, index=link.index)
    out.loc[g.index] = g["GVKEY"].astype(float)
    return out, n_tie


def main() -> None:
    ours = pd.read_parquet(DATA / "bond_firm_link.parquet", columns=["cusip", "date", "permno", "permco", "gvkey"])
    ours["cusip"] = ours["cusip"].astype("string").str.strip().str.upper()
    n0 = len(ours)
    th = their_permno()
    link = ours.copy()
    link["mo"] = _mo(link["date"])
    inkp = link["cusip"].isin(th.index)
    link["o2_source"] = np.where(inkp, "theirs", "ours")
    link["permno_ours"] = link["permno"]
    link["gvkey_ours"] = link["gvkey"]
    link.loc[inkp, "permno"] = link.loc[inkp, "cusip"].map(th).astype(float)
    hdr = pd.read_csv(HEADER, usecols=["PERMNO", "PERMCO"]).drop_duplicates("PERMNO").set_index("PERMNO")["PERMCO"]
    link.loc[inkp, "permco"] = link.loc[inkp, "permno"].map(hdr)
    cr = load_crsp_monthly()
    gv, n_tie = ccm_gvkey(link, cr)
    link["gvkey_source"] = "ours"
    same = inkp & (pd.to_numeric(link["permno"], errors="coerce").astype(float).to_numpy()
                   == pd.to_numeric(link["permno_ours"], errors="coerce").astype(float).to_numpy())
    fill = (inkp & gv.isna() & same).astype(bool)
    link.loc[inkp, "gvkey"] = gv[inkp]
    link.loc[fill, "gvkey"] = link.loc[fill, "gvkey_ours"]
    link.loc[inkp, "gvkey_source"] = np.where(gv[inkp].notna().to_numpy(), "ccm",
                                              np.where(fill[inkp].to_numpy(), "ours_same_permno", "none"))
    assert len(link) == n0 and not link.duplicated(["cusip", "date"]).any()
    out = link[["cusip", "date", "permno", "permco", "gvkey", "o2_source", "gvkey_source"]].copy()
    for c in ("permno", "permco", "gvkey"):
        out[c] = pd.to_numeric(out[c], errors="coerce").astype("Int64")
    out.to_parquet(OUT, index=False)
    w = link[(pd.to_datetime(link["date"]) >= "2003-08-01") & (pd.to_datetime(link["date"]) <= "2020-09-30")]
    wk = w[w.o2_source == "theirs"]
    print(f"wrote {OUT}: {len(out):,} bond-months; their bonds {int(link.loc[inkp, 'cusip'].nunique()):,} on "
          f"{int(inkp.sum()):,} bond-months; window bond-months on their permno {len(wk):,}")
    print(f"  window, their bonds: permno differs from ours on {int((wk.permno.astype(float) != wk.permno_ours.astype(float)).sum()):,} "
          f"(ours missing on {int(wk.permno_ours.isna().sum()):,}); gvkey from CCM {100 * (wk.gvkey_source == 'ccm').mean():.2f}%, "
          f"from ours (same permno) {100 * (wk.gvkey_source == 'ours_same_permno').mean():.2f}%, none "
          f"{100 * (wk.gvkey_source == 'none').mean():.2f}%; gvkey differs from ours on "
          f"{int((wk.gvkey.astype(float) != wk.gvkey_ours.astype(float)).sum()):,}; CCM ties decided {n_tie:,} rows")


if __name__ == "__main__":
    main()
