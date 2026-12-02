"""
Bond-month to firm link, version 2.

One row per (cusip, month) with the CRSP security (permno), the CRSP company (permco) and the
Compustat company (gvkey) behind the bond, and the evidence for each.

Order, per bond-month:
  0. documented overrides (docs/link_overrides.csv): a permno named as wrong for these
     bonds is removed or replaced, or a successor is named where the linker is silent, each row
     with its public evidence (applies_when_silent: 0 only on the linker's answer, 1 always, 2 only
     where the linker is silent);
  1. OSBAP's 2026 bond-firm linker (data/bond_firm_linker_2026/fl_linker.parquet), joined on the
     bond and the month inside the EVIDENCE window w0..w1 (OSBAP's own instruction for equity joins);
  2. the issuer's own listed security: the bond's FISD issuer CUSIP6 equals a CRSP security's
     CUSIP9[:6] in that month (identifier evidence; the class with the largest market cap if several);
  3. (SUCCESSOR_RULE) where the 2026 linker is silent for the month, the security that BOTH the OSBAP
     panel's own permno and the WRDS bond-CRSP link name for the bond (two independent vendor tables
     agreeing), if it is listed that month and no override names it as wrong. This restores the bonds
     whose issuer was acquired after the linker's evidence window ended (the acquirer carries them) and
     is flagged as source "vendors_agree" so every such bond-month can be reviewed.
  4. none. Ticker-based matching is not used: ticker matches name wrong firms.

Listing guard: a permno is kept only in months inside its CRSP listing (whole months, CRSP header)
and only if it is in our CRSP header at all.
permco: the CRSP header's PERMCO of the permno (static, one per security).
gvkey: CCM's gvkey for the chosen permno in the month, link types LC and LU, primary
markers P and C (WRDS's recommended filter), the month inside LINKDT..LINKENDDT; a tie between two
gvkeys is broken by Compustat's CUSIP6 equal to the security's monthly CUSIP6, else the lowest gvkey;
where CCM has no link, the 2026 linker's gvkey.
Flags: own_listed (the issuer's own security is listed that month), chosen_is_own,
link_source, linker_rung, linker_confidence, gvkey_source. A bond-month whose issuer is listed but
whose permno is another company is a "parent link, unadjudicated", not an error, until reviewed.

Run:  python3 reference_pipeline/build_bond_firm_link.py
Out:  data/bond_firm_link.parquet; data/_build/link_review/ (the review lists)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

DATA = Path("data")
OUT = DATA / "bond_firm_link.parquet"
REVIEW = DATA / "_build" / "link_review"
OVERRIDES = Path("docs") / "link_overrides.csv"
LINKER = DATA / "bond_firm_linker_2026" / "fl_linker.parquet"
HEADER = DATA / "CRSP Stock Header Information.csv"
CCM_A = DATA / "CRSP:Compustat Merged - Fundamentals Annual(vol3).csv"
CRSP_M = DATA / "CRSP Quarterly Update Stock - Version 2 Monthly Stock File .csv"
START = "1999-01-01"
SUCCESSOR_RULE = True      # step 3; False leaves those bond-months unlinked
BCL = DATA / "Bond_CRSP_Link.csv"


def _mo(s) -> np.ndarray:
    return pd.to_datetime(s).values.astype("datetime64[M]")


def _mkey(permno, mo) -> np.ndarray:
    """One integer per (permno, month): permno x 10^4 + months since 1990-01."""
    m = (pd.to_datetime(mo).values.astype("datetime64[M]") - np.datetime64("1990-01", "M")).astype("int64")
    return np.asarray(permno, dtype="int64") * 10_000 + m


def load_crsp_monthly() -> pd.DataFrame:
    """(PERMNO, mo, CUSIP9, PERMCO, MthCap) from the main monthly file and every extra file."""
    parts = []
    for f in [CRSP_M] + sorted(DATA.glob("*Monthly Stock File*extra*.csv")):
        cols = pd.read_csv(f, nrows=0).columns
        use = [c for c in ["PERMNO", "PERMCO", "CUSIP9", "MthCalDt", "MthCap"] if c in cols]
        d = pd.read_csv(f, usecols=use, dtype={"CUSIP9": "string"})
        if "CUSIP9" not in d.columns:
            d["CUSIP9"] = pd.NA
        parts.append(d)
    m = pd.concat(parts, ignore_index=True)
    m["mo"] = _mo(m["MthCalDt"])
    m["MthCap"] = pd.to_numeric(m["MthCap"], errors="coerce")
    m = m.drop_duplicates(["PERMNO", "mo"])
    m["c6"] = m["CUSIP9"].astype("string").str.strip().str.upper().str[:6]
    return m[["PERMNO", "PERMCO", "mo", "c6", "MthCap"]]


def main() -> None:
    REVIEW.mkdir(parents=True, exist_ok=True)
    # ---- the panel's bond-months and the FISD issuer --------------------------------------
    p = pq.read_table(DATA / "main_panel_2025.parquet",
                      columns=["cusip", "date", "issuer_cusip", "permno"]).to_pandas()
    p["date"] = pd.to_datetime(p["date"])
    p = p[p["date"] >= START].copy()
    p["mo"] = _mo(p["date"])
    p["cusip"] = p["cusip"].astype("string").str.strip().str.upper()
    p["ic6"] = p["issuer_cusip"].astype("string").str.strip().str.upper().str[:6]
    link = p[["cusip", "mo", "ic6"]].reset_index(drop=True)
    link["panel_permno"] = pd.to_numeric(p["permno"], errors="coerce").to_numpy()
    link["me"] = pd.to_datetime(link["mo"]) + pd.offsets.MonthEnd(0)
    n0 = len(link)
    print(f"panel bond-months {n0:,}  unique cusips {link.cusip.nunique():,}")

    mi = pq.read_table(DATA / "FISD_Mergent" / "fisd_mergedissue.parquet",
                       columns=["complete_cusip", "issuer_id"]).to_pandas()
    mi["cusip"] = mi["complete_cusip"].astype("string").str.strip().str.upper()
    ib = pq.read_table(DATA / "FISD_Mergent" / "fisd_mergedissuer.parquet",
                       columns=["issuer_id", "legal_name"]).to_pandas()
    names = mi.merge(ib, on="issuer_id", how="left").drop_duplicates("cusip")[["cusip", "legal_name"]]
    link = link.merge(names, on="cusip", how="left")
    link["fisd_name"] = link["legal_name"].astype("string").str.upper().fillna("")
    link = link.drop(columns=["legal_name"])
    assert len(link) == n0

    # ---- 1. OSBAP's 2026 linker, evidence window -------------------------------------------
    fl = pd.read_parquet(LINKER, columns=["cusip9", "w0", "w1", "permno", "permco", "gvkey", "rung", "confidence"])
    fl["cusip9"] = fl["cusip9"].astype("string").str.strip().str.upper()
    fl = fl[fl["cusip9"].isin(set(link["cusip"]))]
    cand = link[["cusip", "me"]].reset_index().merge(fl, left_on="cusip", right_on="cusip9", how="inner")
    cand = cand[(cand["me"] >= cand["w0"]) & (cand["me"] <= cand["w1"])]
    assert not cand.duplicated("index").any(), "the 2026 linker's evidence windows overlap for one bond"
    cand = cand.set_index("index")
    link["permno"] = np.nan
    link.loc[cand.index, "permno"] = cand["permno"].astype(float)
    link["linker_gvkey"] = np.nan
    link.loc[cand.index, "linker_gvkey"] = pd.to_numeric(cand["gvkey"], errors="coerce")
    link["linker_rung"] = ""
    link.loc[cand.index, "linker_rung"] = cand["rung"].astype(str)
    link["linker_confidence"] = ""
    link.loc[cand.index, "linker_confidence"] = cand["confidence"].astype(str)
    link["source"] = np.where(link["permno"].notna(), "linker_2026", "")
    print(f"  step 1  2026 linker (evidence window)  permno {100*link.permno.notna().mean():6.2f}%")
    del cand, fl

    # ---- 0. documented overrides (applied to step 1's answer) -----------------------------
    ov = pd.read_csv(OVERRIDES, dtype={"cusip6": "string", "issuer_pattern": "string"})
    link["override"] = ""
    blocked_pairs = []                # (row, permno) pairs an override names as wrong; a row can have several
    n_ov = 0
    for r in ov.itertuples(index=False):
        mask = pd.Series(True, index=link.index)
        if pd.notna(r.permno):
            mask &= link["permno"].eq(float(r.permno))
        if isinstance(r.issuer_pattern, str) and r.issuer_pattern:
            hit = link["fisd_name"].str.contains(r.issuer_pattern, regex=True)
            mask &= (~hit if int(r.pattern_negate) == 1 else hit)
        if isinstance(r.cusip6, str) and r.cusip6:
            mask &= link["cusip"].str[:6].eq(r.cusip6)
        if pd.notna(r.from_date):
            mask &= link["me"] >= pd.Timestamp(r.from_date)
        if pd.notna(r.before_date):
            mask &= link["me"] < pd.Timestamp(r.before_date)
        if pd.notna(r.permno) and pd.isna(r.replacement):
            # the same permno must not come back through step 3 on these bond-months
            # only rows where step 3 could restore this permno (OSBAP names it); keeps the pair list small
            blk = link["panel_permno"].eq(float(r.permno))
            if isinstance(r.issuer_pattern, str) and r.issuer_pattern:
                hit = link["fisd_name"].str.contains(r.issuer_pattern, regex=True)
                blk &= (~hit if int(r.pattern_negate) == 1 else hit)
            if pd.notna(r.from_date):
                blk &= link["me"] >= pd.Timestamp(r.from_date)
            if pd.notna(r.before_date):
                blk &= link["me"] < pd.Timestamp(r.before_date)
            blocked_pairs.append(pd.DataFrame({"index": link.index[blk.to_numpy()],
                                               "blocked": float(r.permno)}))
        if int(r.applies_when_silent) == 0:       # 0: only where the linker named a permno
            mask &= link["permno"].notna()
        elif int(r.applies_when_silent) == 2:     # 2: only where the linker is silent (a successor link)
            mask &= link["permno"].isna()
        m = mask.to_numpy()
        if not m.any():
            continue
        n_ov += int(m.sum())
        link.loc[m, "override"] = r.label
        link.loc[m, "permno"] = np.nan if pd.isna(r.replacement) else float(r.replacement)
        link.loc[m, "linker_gvkey"] = np.nan    # the linker's gvkey belongs to the permno overridden
        link.loc[m, "source"] = np.where(pd.isna(r.replacement), "override_removed", "override")
    print(f"  step 0  overrides applied on {n_ov:,} bond-months ({OVERRIDES})")

    # ---- 2. the issuer's own listed security, by CUSIP6 that month -----------------------
    cr = load_crsp_monthly()
    own = cr.dropna(subset=["c6"])[["c6", "mo", "PERMNO", "MthCap"]]
    need = link["permno"].isna() & link["ic6"].notna()
    c2 = link.loc[need, ["ic6", "mo"]].reset_index().merge(own, left_on=["ic6", "mo"], right_on=["c6", "mo"], how="inner")
    c2 = c2.sort_values(["index", "MthCap"], ascending=[True, False]).drop_duplicates("index").set_index("index")
    link.loc[c2.index, "permno"] = c2["PERMNO"].astype(float)
    link.loc[c2.index, "source"] = "issuer_cusip"
    print(f"  step 2  issuer's own security by CUSIP6  permno {100*link.permno.notna().mean():6.2f}%  (added {len(c2):,})")
    # ---- 3. where the linker is silent: the security both vendor tables name ---------------
    if SUCCESSOR_RULE:
        b = pd.read_csv(BCL, usecols=["CUSIP", "PERMNO", "link_startdt", "link_enddt"]).dropna(subset=["PERMNO"])
        b["CUSIP"] = b["CUSIP"].astype("string").str.strip().str.upper()
        b["m0"] = _mo(pd.to_datetime(b["link_startdt"], errors="coerce").fillna(pd.Timestamp("1900-01-01")))
        b["m1"] = _mo(pd.to_datetime(b["link_enddt"], errors="coerce").fillna(pd.Timestamp("2099-12-31")))
        need3 = link["permno"].isna() & link["panel_permno"].notna() & (link["source"] != "override_removed")
        c3 = link.loc[need3, ["cusip", "mo", "panel_permno"]].reset_index().merge(
            b[["CUSIP", "PERMNO", "m0", "m1"]], left_on="cusip", right_on="CUSIP", how="inner")
        c3 = c3[(c3["mo"] >= c3["m0"]) & (c3["mo"] <= c3["m1"]) & (c3["PERMNO"] == c3["panel_permno"])]
        if blocked_pairs:             # refuse every permno any override names as wrong for the bond-month
            bp = pd.concat(blocked_pairs, ignore_index=True).drop_duplicates()
            c3 = c3.merge(bp, left_on=["index", "panel_permno"], right_on=["index", "blocked"],
                          how="left", indicator=True)
            c3 = c3[c3["_merge"] == "left_only"].drop(columns=["blocked", "_merge"])
        c3 = c3.drop_duplicates("index").set_index("index")
        link.loc[c3.index, "permno"] = c3["panel_permno"].astype(float)
        link.loc[c3.index, "source"] = "vendors_agree"
        print(f"  step 3  both vendor tables agree (linker silent)  permno {100*link.permno.notna().mean():6.2f}%  (added {len(c3):,})")
    # the flag for every row: is the issuer's own security listed this month, and is it the one chosen?
    own_any = own.drop_duplicates(["c6", "mo"])[["c6", "mo"]].assign(own_listed=True)
    link = link.merge(own_any, left_on=["ic6", "mo"], right_on=["c6", "mo"], how="left").drop(columns=["c6"])
    link["own_listed"] = link["own_listed"].notna() & link["own_listed"].astype("boolean").fillna(False)
    chosen_c6 = pd.Series(cr["c6"].astype(object).fillna("").to_numpy(), index=_mkey(cr["PERMNO"], cr["mo"]))
    chosen_c6 = chosen_c6[~chosen_c6.index.duplicated()]
    has = link["permno"].notna()
    keys = _mkey(link.loc[has, "permno"].astype("int64"), link.loc[has, "mo"])
    link["chosen_is_own"] = False
    _sec = pd.Series(keys).map(chosen_c6).fillna("").to_numpy().astype(str)
    _iss = link.loc[has, "ic6"].astype(object).fillna("").to_numpy().astype(str)
    link.loc[has, "chosen_is_own"] = (_sec == _iss) & (_iss != "")
    assert len(link) == n0

    # ---- listing guard and permco, from the CRSP header -----------------------------------
    h = pd.read_csv(HEADER, usecols=["PERMNO", "PERMCO", "SecurityBegDt", "SecurityEndDt", "SecurityNm"], low_memory=False)
    h["b"] = _mo(h["SecurityBegDt"])
    h["e"] = _mo(h["SecurityEndDt"])
    # an exchange-traded fund is never an issuer's own equity (CRSP names the share class after the
    # first semicolon: COM for common shares, CEFNONE for closed-end funds, which include the listed
    # business development companies that issue bonds, ETFNONE for exchange-traded funds)
    h["etf"] = h["SecurityNm"].astype(str).str.split(";").str[1].str.strip().str.startswith("ETF")
    h = h.drop_duplicates("PERMNO").set_index("PERMNO")
    pn = link["permno"]
    inhdr = pn.isin(h.index)
    b = pn.map(h["b"]); e = pn.map(h["e"])
    inside = inhdr & (link["mo"] >= b) & (link["mo"] <= e)
    is_etf = pn.map(h["etf"]).fillna(False).astype(bool)
    out_guard = pn.notna() & (~inside | is_etf)
    link.loc[out_guard, "source"] = np.where(is_etf[out_guard], "guard_etf",
                                             np.where(inhdr[out_guard], "guard_outside_listing", "guard_not_in_header"))
    link.loc[out_guard, "permno"] = np.nan
    print(f"  guard   removed {int(out_guard.sum()):,} bond-months (outside the listing, not in the header, "
          f"or an exchange-traded fund: {int(is_etf.sum()):,})")
    link["permco"] = link["permno"].map(h["PERMCO"])

    # ---- gvkey from CCM for the chosen permno -------------------------------
    cc = pd.read_csv(CCM_A, usecols=["GVKEY", "LINKPRIM", "LINKTYPE", "LPERMNO", "LINKDT", "LINKENDDT", "cusip"],
                     dtype={"cusip": "string"})
    cc = cc[cc["LINKTYPE"].isin(["LC", "LU"]) & cc["LINKPRIM"].isin(["P", "C"])].dropna(subset=["LPERMNO"])
    cc["lo"] = _mo(pd.to_datetime(cc["LINKDT"], errors="coerce").fillna(pd.Timestamp("1900-01-01")))
    cc["hi"] = _mo(pd.to_datetime(cc["LINKENDDT"], errors="coerce").fillna(pd.Timestamp("2099-12-31")))
    cc["cc6"] = cc["cusip"].str.strip().str.upper().str[:6]
    cc = (cc.groupby(["LPERMNO", "GVKEY"], as_index=False)
            .agg(lo=("lo", "min"), hi=("hi", "max"), cc6=("cc6", "first")))
    cc["LPERMNO"] = cc["LPERMNO"].astype("int64")
    hasp = link["permno"].notna()
    g = link.loc[hasp, ["permno", "mo", "ic6"]].reset_index()
    g["pn"] = g["permno"].astype("int64")
    g = g.merge(cc, left_on="pn", right_on="LPERMNO", how="inner")
    g = g[(g["mo"] >= g["lo"]) & (g["mo"] <= g["hi"])]
    sec_c6 = pd.Series(_mkey(g["pn"], g["mo"])).map(chosen_c6).fillna("").to_numpy().astype(str)
    g["tie_cusip"] = (g["cc6"].astype(object).fillna("").to_numpy().astype(str) == sec_c6).astype(int)
    g = g.sort_values(["index", "tie_cusip", "GVKEY"], ascending=[True, False, True])
    n_tie = int(g.duplicated("index", keep=False).sum())
    g = g.drop_duplicates("index").set_index("index")
    link["gvkey"] = np.nan
    link.loc[g.index, "gvkey"] = g["GVKEY"].astype(float)
    link["gvkey_source"] = np.where(link["gvkey"].notna(), "ccm",
                                    np.where(link["linker_gvkey"].notna() & hasp, "linker_2026", ""))
    fb = link["gvkey"].isna() & link["linker_gvkey"].notna() & hasp
    link.loc[fb, "gvkey"] = link.loc[fb, "linker_gvkey"]
    print(f"  gvkey   CCM for the chosen permno {100*(link.gvkey_source=='ccm').mean():6.2f}%; "
          f"the linker's where CCM has none {100*fb.mean():6.2f}%; ties decided {n_tie:,} rows")

    # ---- integrity, output ----------------------------------------------------------------
    assert len(link) == n0, f"row count changed: {n0:,} -> {len(link):,}"
    assert not link.duplicated(["cusip", "mo"]).any(), "duplicate (cusip, mo) rows"
    link.loc[link["source"] == "", "source"] = "unlinked"
    for c in ("permno", "permco", "gvkey"):
        link[c] = pd.to_numeric(link[c], errors="coerce").astype("Int64")
    out = link[["cusip", "mo", "permno", "permco", "gvkey", "source", "override", "linker_rung",
                "linker_confidence", "own_listed", "chosen_is_own", "gvkey_source"]].rename(columns={"mo": "date"})
    out.to_parquet(OUT, index=False, compression="zstd")
    print(f"\nwrote {OUT}  rows {len(out):,}")

    win = (out["date"] >= np.datetime64("2003-08", "M")) & (out["date"] <= np.datetime64("2020-09", "M"))
    w = out[win]
    va = w[w["source"] == "vendors_agree"]
    if len(va):
        (va.merge(link[["cusip", "mo", "fisd_name"]].rename(columns={"mo": "date"}), on=["cusip", "date"], how="left")
           .groupby(["fisd_name", "permno"]).agg(n=("date", "size"), first=("date", "min"), last=("date", "max"))
           .sort_values("n", ascending=False).to_csv(REVIEW / "vendors_agree_step3.csv"))
        print(f"step 3 (vendors agree) window bond-months: {len(va):,} on {va.cusip.nunique():,} bonds; list in "
              f"{REVIEW / 'vendors_agree_step3.csv'}")
    print(f"\nwindow bond-months {len(w):,}: permno {100*w.permno.notna().mean():.2f}%  gvkey {100*w.gvkey.notna().mean():.2f}%")
    print("source mix (window):")
    print((100 * w["source"].value_counts(normalize=True)).round(2).to_string())
    print("linker rung (window, linked by the linker):")
    print(w.loc[w.source == "linker_2026", "linker_rung"].value_counts().to_string())
    # review list: the issuer is listed but the chosen security is another company
    rev = w[w["own_listed"] & w["permno"].notna() & ~w["chosen_is_own"]]
    print(f"\nparent link, unadjudicated (issuer listed, another security chosen): {len(rev):,} window bond-months")
    rev.groupby(["cusip"]).agg(n=("date", "size"), permno=("permno", "first"), first=("date", "min"),
                               last=("date", "max")).sort_values("n", ascending=False).to_csv(
        REVIEW / "parent_link_unadjudicated.csv")
    nol = w[w["permno"].isna() & w["own_listed"]]
    print(f"issuer listed but no permno chosen (should be 0): {len(nol):,}")
    print(f"no permno (window): {int(w.permno.isna().sum()):,}")
    print("\ncoverage by year (% of bond-months):")
    out["yr"] = pd.to_datetime(out["date"]).dt.year
    print(out.groupby("yr").agg(n=("cusip", "size"), permno=("permno", lambda s: 100 * s.notna().mean()),
                                gvkey=("gvkey", lambda s: 100 * s.notna().mean())).round(1).to_string())


if __name__ == "__main__":
    sys.exit(main())
