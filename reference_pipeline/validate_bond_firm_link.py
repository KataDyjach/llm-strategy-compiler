"""
Link-validation gate: is each bond attached to the RIGHT firm?

build_bond_firm_link.py (version 2) produces (cusip, month) -> (permno, permco, gvkey). Coverage is
not correctness. This script asks the separate question: where a link exists, is the linked firm
the firm that actually issued the bond?

THE LINK BEING CHECKED (from build_bond_firm_link.py's docstring), per bond-month, in order:
  0. documented overrides (docs/link_overrides.csv): a permno named as wrong for the bonds is
     removed (source "override_removed") or replaced, or a successor is named where the linker
     is silent (source "override"); every such row carries the override's label in the column
     "override" and its public evidence in the overrides file;
  1. OSBAP's 2026 bond-firm linker, joined on the bond and the month inside the linker's evidence
     window (source "linker_2026");
  2. the issuer's own listed security: the bond's FISD issuer CUSIP6 equals a CRSP security's
     CUSIP9[:6] that month (source "issuer_cusip");
  3. where the linker is silent, the security that both the OSBAP panel's own permno and the WRDS
     bond-CRSP link name for the bond (source "vendors_agree");
  then the listing guard: a permno outside its CRSP listing months, absent from the CRSP header,
  or an exchange-traded fund is removed (sources "guard_outside_listing", "guard_not_in_header",
  "guard_etf"). gvkey is CCM's for the chosen permno (link types LC and LU, LINKPRIM P and C, the
  month inside LINKDT..LINKENDDT), else the 2026 linker's.

WHY THE OBVIOUS TEST IS NOT ENOUGH.  A test of only whether the bond's CUSIP first six characters
(the issuer) equal the CRSP equity's CUSIP first six fails on every bond issued by a financing
subsidiary, and those links are CORRECT: Ford Motor Credit (34539C) has no traded equity, so its
bonds belong to Ford Motor Co (345370). The same holds for GMAC/General Motors, John Deere
Capital/Deere, American Honda Finance/Honda, Paccar Financial/Paccar. A CUSIP6 mismatch on those
is evidence of nothing.

FISD's own parent_id does not repair it. In this extract parent_id points outside
fisd_mergedissuer's rows: Ford Motor Credit's parent_id 43867 resolves to AON PLC, American Honda
Finance's 48365 to ALGECO SCOTSMAN GLOBAL FIN 2 PLC. Those are not the parents. parent_id is
therefore not used.

WHAT ADJUDICATES INSTEAD.  WRDS publishes its own bond-to-CRSP link (Bond_CRSP_Link, identical to
the bondcrsp_link supplied inside the FISD extract). It resolves the subsidiary-to-parent problem,
and it is not an input to steps 0, 1 and 2 of the link, so on those rows it is an independent
second opinion and, where it speaks, it decides. It IS an input to step 3: a "vendors_agree" row
exists only because the WRDS link names the same permno, so T1 passes on it by construction.
Those rows are excluded from T1 (t1_independent is False), decided by the CUSIP6 and SIC tests,
and reported separately. The label "bondcrsp" (the fallback of the earlier link, permno taken
from this table) is excluded the same way if an older link file is read.

Tests, per bond-month:

  T1  AUTHORITY.  Our permno against the WRDS bond-CRSP link's permno for
      the same bond, with the bond-month inside link_startdt/link_enddt (whole months).
      Decides the verdict wherever it is defined and independent.
  T1b PERMCO.  Where T1 disagrees, do the two permnos share a CRSP permco?
      Same company, different security. Counts as agreement.
  T2  CUSIP6, contemporaneous.  FISD issuer_cusip[:6] against the CRSP
      CUSIP9[:6] on that permno's row for that month.
  T3  CUSIP6, header.  Same against CRSP HdrCUSIP[:6], the permno's most
      recent CUSIP. Catches issuers that changed CUSIP mid-life.
  T4  SIC, two digit.  FISD's sic_code for the issuer against CRSP SICCD.
      Weak: two unrelated banks both code 6020. Used only as a tiebreak.
  T5  gvkey CUSIP6.  Compustat's own cusip[:6] for the linked gvkey against
      FISD issuer_cusip[:6].
  T6  gvkey <-> permno.  Does CCM itself say this gvkey belongs to this permno, with the
      bond-month inside LINKDT/LINKENDDT of one link record (whole months), counting only
      primary links (LINKPRIM P or C, WRDS's recommended filter and the one the link builder
      uses) when the CCM file has LINKPRIM?
  T7  Temporal validity.  Is there a CRSP monthly row for (permno, month) in any of the four
      CRSP monthly files (main, extra_11, extra_66, extra_288)?

  FINSUB is not a test but a label: the FISD issuer name carries a financing
  token (CREDIT, CAPITAL, ACCEPTANCE, FINANCIAL, FUNDING, LEASING, ...) and
  its SIC is 60-67 while the linked equity's is not. It explains CUSIP6
  mismatches rather than excusing them.

VERDICT, in order of authority:
  NO_LINK   no permno at all
  OVERRIDE (documented)
            the permno was set by a documented override (source "override"): the override's
            evidence decides it, not the WRDS link, so it is never counted as FAIL. The basis
            keeps what the tests found.
  PASS      T1 or T1b agrees; or, where T1 is silent or not independent, T2 or T3 matches;
            or, where no CUSIP6 exists on one side, T4 agrees
  FAIL      T1 (independent) disagrees and T1b disagrees
  SUSPECT   T1 silent or not independent, CUSIP6 present on both sides and disagreeing.
            Printed as "parent link, unadjudicated": most of these are a finance subsidiary's
            bond on its parent's stock, a right link, not an error, until a review says otherwise
  NO_TEST   no evidence available on either side

PASS MEANS AGREEMENT, NOT PROOF. The WRDS link and the OSBAP linkers share wrong links around
corporate events (a merger that never closed, a spin-off, a subsidiary that is listed itself) and
after reused tickers, so a bond-month can PASS T1 and still name the wrong company. The linkage
audit (tools/linkage_audit_2026_09_27.py, sections E and G) is the check for those.

DATA NOTES
  - All four CRSP monthly files are read; extra_288 has no CUSIP9 and no SICCD, so T2 is
    undefined on its rows and T4 uses the CRSP header's SICCD, flagged in crsp_sic_from_header.
    PERMCO (T1b) comes from the header and all four files.
  - T1 and T6 compare whole months, as the link builder does: a link record that starts or ends
    inside a month covers that month.
  - T6 is tested record by record, so a month in a gap between two CCM link records of the same
    (gvkey, permno) is not covered.
  - GVKEY 0, a placeholder in OSBAP linker files, is treated as missing, not as a firm.

Run:  python3 reference_pipeline/validate_bond_firm_link.py
Out:  data/bond_firm_link_validation.parquet   one row per bond-month, the
      verdict, the basis it was decided on, and every test's raw outcome, so
      a caller can drop FAIL rows or re-derive a different rule.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from pathlib import Path

DATA = Path("data")
FISD = DATA / "FISD_Mergent"
CRSP_M = DATA / "CRSP Quarterly Update Stock - Version 2 Monthly Stock File .csv"
CRSP_EXTRA = sorted(DATA.glob("Monthly Stock File(extra_*_PERMNO).csv"))
CRSP_HDR = DATA / "CRSP Stock Header Information.csv"
CCM_A = DATA / "CRSP:Compustat Merged - Fundamentals Annual(vol3).csv"
WRDS_LINK = DATA / "Bond_CRSP_Link.csv"
OUT = DATA / "bond_firm_link_validation.parquet"

FIN_TOKENS = (" CR ", " CREDIT", " CAP ", " CAPITAL", " ACCEP", " FIN ", " FINL",
              " FINANCE", " FINANCIAL", " FDG", " FUNDING", " LEASING", " LEASE",
              " CR CO", " ACCEPTANCE")


def c6(s: pd.Series) -> pd.Series:
    x = s.astype("string").str.strip().str.upper().str[:6]
    return x.where(x.str.len() == 6)


def sic2(s: pd.Series) -> pd.Series:
    x = pd.to_numeric(s, errors="coerce")
    return (x // 100).astype("Int64")


def main() -> None:
    link = pq.read_table(DATA / "bond_firm_link.parquet").to_pandas()
    link["date"] = pd.to_datetime(link["date"])
    link["mo"] = link["date"].dt.to_period("M")
    link["cusip"] = link["cusip"].astype("string").str.strip().str.upper()
    link["permno_i"] = pd.to_numeric(link["permno"], errors="coerce").astype("Int64")
    link["gvkey_i"] = pd.to_numeric(link["gvkey"], errors="coerce").astype("Int64")
    # GVKEY 0 is a placeholder in OSBAP linker files, not a firm
    n_g0 = int((link["gvkey_i"] == 0).sum())
    link.loc[link["gvkey_i"] == 0, "gvkey_i"] = pd.NA
    n0 = len(link)
    print(f"link rows                          {n0:,}")
    print(f"  gvkey 0 treated as missing       {n_g0:,}")

    # ------------------------------------------------- FISD: bond -> issuer
    iss = pq.read_table(FISD / "fisd_mergedissue.parquet",
                        columns=["complete_cusip", "issuer_cusip", "issuer_id"]).to_pandas()
    iss["cusip"] = iss["complete_cusip"].astype("string").str.strip().str.upper()
    iss["fisd_c6"] = c6(iss["issuer_cusip"])
    iss = iss.dropna(subset=["cusip"]).drop_duplicates("cusip")
    link = link.merge(iss[["cusip", "fisd_c6", "issuer_id"]], on="cusip", how="left")

    isr = pq.read_table(FISD / "fisd_mergedissuer.parquet",
                        columns=["issuer_id", "sic_code", "cusip_name"]).to_pandas()
    isr = isr.drop_duplicates("issuer_id")
    isr["fisd_sic2"] = sic2(isr["sic_code"])
    nm = " " + isr["cusip_name"].astype("string").str.upper().fillna("") + " "
    isr["fin_name"] = np.logical_or.reduce([nm.str.contains(t, regex=False).values
                                            for t in FIN_TOKENS])
    link = link.merge(isr[["issuer_id", "fisd_sic2", "cusip_name", "fin_name"]],
                      on="issuer_id", how="left")
    print(f"  FISD issuer_cusip on the bond    {100*link.fisd_c6.notna().mean():6.2f}%")

    # ------------------------------------------- T1: WRDS bond -> CRSP link
    w = pd.read_csv(WRDS_LINK, usecols=["CUSIP", "PERMNO", "PERMCO",
                                        "link_startdt", "link_enddt"],
                    dtype={"CUSIP": "string"})
    w["CUSIP"] = w["CUSIP"].str.strip().str.upper()
    w["link_startdt"] = pd.to_datetime(w["link_startdt"], errors="coerce").fillna(
        pd.Timestamp("1900-01-01"))
    w["link_enddt"] = pd.to_datetime(w["link_enddt"], errors="coerce").fillna(
        pd.Timestamp("2099-12-31"))
    w = w[w["CUSIP"].isin(set(link["cusip"].dropna()))]
    # one bond can have several permnos over its life; keep them all and test
    # whether OUR permno is among those valid in the bond-month
    cand = link[["cusip", "mo", "permno_i"]].reset_index().merge(
        w, left_on="cusip", right_on="CUSIP", how="inner")
    # Whole months, as build_bond_firm_link.py step 2 (lines 67-69): a link that
    # starts or ends inside a month covers that month.
    cand = cand[(cand["mo"] >= cand["link_startdt"].dt.to_period("M"))
                & (cand["mo"] <= cand["link_enddt"].dt.to_period("M"))]
    agree = cand.assign(hit=cand["PERMNO"] == cand["permno_i"]).groupby("index")["hit"].max()
    covered = cand.groupby("index").size()
    link["t1_authority"] = pd.Series(pd.NA, index=link.index, dtype="boolean")
    link.loc[covered.index, "t1_authority"] = agree.astype("boolean")
    # T1 is circular where this table is part of the link's own evidence: source
    # 'vendors_agree' (builder step 3 requires the WRDS link to name the same permno)
    # and 'bondcrsp' (the earlier link's fallback, permno taken from this table).
    # Both would check the link against itself, so T1 is not used on them.
    NOT_INDEP = ["bondcrsp", "vendors_agree"]
    link["t1_independent"] = ~link["source"].astype("string").isin(NOT_INDEP).fillna(False)
    # Bond-months whose permno was set or removed by docs/link_overrides.csv. A row whose
    # permno an override removed and step 2 then refilled (source issuer_cusip, column
    # "override" still non-empty) is tested normally: its permno did not come from the override.
    link["from_override"] = (link["source"].astype("string")
                             .isin(["override", "override_removed"]).fillna(False))
    if "override" in link.columns:
        _lab = link["override"].astype("string").fillna("").str.strip() != ""
        print(f"  override label present {int(_lab.sum()):,}; permno set or removed by the "
              f"override {int(link['from_override'].sum()):,}")

    # T1b: same permco
    # PERMCO of every permno, from the CRSP header and all four monthly files, so a
    # permno that exists only in an extra download is seen too.
    _pc = [pd.read_csv(f, usecols=["PERMNO", "PERMCO"]) for f in [CRSP_HDR, CRSP_M] + CRSP_EXTRA]
    pc = (pd.concat(_pc, ignore_index=True).dropna()
            .drop_duplicates("PERMNO").set_index("PERMNO")["PERMCO"])
    cand["our_permco"] = cand["permno_i"].map(pc)
    same_co = cand.assign(hit=cand["PERMCO"] == cand["our_permco"]).groupby("index")["hit"].max()
    link["t1b_permco"] = pd.Series(pd.NA, index=link.index, dtype="boolean")
    link.loc[same_co.index, "t1b_permco"] = same_co.astype("boolean")
    d = link["t1_authority"].notna().sum()
    print(f"  WRDS link covers                 {100*d/n0:6.2f}% of bond-months")

    # ------------------------------------------------------- CRSP, monthly
    # All four monthly files. The main file is read first, so where a
    # (permno, month) is in two files the main file's row is kept. extra_288 has
    # no CUSIP9 and no SICCD: T2 is undefined on its rows and T4 falls back to
    # the CRSP header's SICCD (flagged in crsp_sic_from_header).
    need = set(link["permno_i"].dropna().astype(int))
    want = ["PERMNO", "MthCalDt", "HdrCUSIP", "CUSIP9", "SICCD"]
    keep = []
    for f in [CRSP_M] + CRSP_EXTRA:
        have = set(pd.read_csv(f, nrows=0).columns)
        for ch in pd.read_csv(f, usecols=[c for c in want if c in have], chunksize=500_000,
                              dtype={"HdrCUSIP": "string", "CUSIP9": "string"}):
            ch = ch[ch["PERMNO"].isin(need)].copy()
            if len(ch):
                for c in want:
                    if c not in ch.columns:
                        ch[c] = pd.NA
                ch["crsp_file"] = "main" if f == CRSP_M else f.name
                keep.append(ch[want + ["crsp_file"]])
    cr = pd.concat(keep, ignore_index=True)
    cr["mo"] = pd.to_datetime(cr["MthCalDt"]).dt.to_period("M")
    cr["crsp_c6"], cr["crsp_hdr_c6"] = c6(cr["CUSIP9"]), c6(cr["HdrCUSIP"])
    hdr_sic = (pd.read_csv(CRSP_HDR, usecols=["PERMNO", "SICCD"]).dropna()
                 .drop_duplicates("PERMNO").set_index("PERMNO")["SICCD"])
    _sic = pd.to_numeric(cr["SICCD"], errors="coerce")
    cr["crsp_sic_from_header"] = _sic.isna() & cr["PERMNO"].map(hdr_sic).notna()
    cr["crsp_sic2"] = sic2(_sic.fillna(cr["PERMNO"].map(hdr_sic)))
    cr = cr.drop_duplicates(["PERMNO", "mo"])
    for f, n in cr["crsp_file"].value_counts().items():
        print(f"  CRSP monthly rows used, {f:<40}{n:>10,}")
    link = link.merge(cr[["PERMNO", "mo", "crsp_file", "crsp_c6", "crsp_hdr_c6", "crsp_sic2",
                          "crsp_sic_from_header"]],
                      left_on=["permno_i", "mo"], right_on=["PERMNO", "mo"], how="left",
                      indicator="_crsp")

    # ------------------------------------------------------ Compustat, CCM
    _cc_cols = ["GVKEY", "LPERMNO", "LINKDT", "LINKENDDT", "datadate", "cusip", "sic"]
    has_linkprim = "LINKPRIM" in set(pd.read_csv(CCM_A, nrows=0).columns)
    cc = pd.read_csv(CCM_A, usecols=_cc_cols + (["LINKPRIM"] if has_linkprim else []),
                     dtype={"cusip": "string"})
    cc["ccm_c6"] = c6(cc["cusip"])
    cc["LINKDT"] = pd.to_datetime(cc["LINKDT"], errors="coerce")
    cc["LINKENDDT"] = pd.to_datetime(cc["LINKENDDT"], errors="coerce").fillna(
        pd.Timestamp("2099-12-31"))
    g = (cc.sort_values("datadate").drop_duplicates("GVKEY", keep="last")[["GVKEY", "ccm_c6"]])
    link = link.merge(g, left_on="gvkey_i", right_on="GVKEY", how="left", suffixes=("", "_g"))

    # T6 record by record and by whole months: a month in a gap between two CCM
    # link records of the same (gvkey, permno) is not covered (the earlier
    # min/max per pair bridged such gaps), and a record that starts inside a
    # month covers that month.
    # Only primary links (LINKPRIM P or C), as the link builder's gvkey step uses.
    if has_linkprim:
        prim = cc["LINKPRIM"].isin(["P", "C"])
        print(f"  T6: CCM rows with LINKPRIM not P or C dropped {int((~prim).sum()):,} "
              f"({cc.loc[~prim, 'LINKPRIM'].value_counts(dropna=False).to_dict()})")
        cc_t6 = cc[prim]
    else:
        print("  T6: the CCM file has no LINKPRIM column; all link records used")
        cc_t6 = cc
    rec = (cc_t6[["GVKEY", "LPERMNO", "LINKDT", "LINKENDDT"]]
             .dropna(subset=["LPERMNO", "LINKDT"]).drop_duplicates().copy())
    rec["LPERMNO"] = rec["LPERMNO"].astype("int64")
    rec["m0"] = rec["LINKDT"].dt.to_period("M")
    rec["m1"] = rec["LINKENDDT"].dt.to_period("M")
    hp = link["gvkey_i"].notna() & link["permno_i"].notna()
    q = (link.loc[hp, ["gvkey_i", "permno_i", "mo"]].reset_index()
             .merge(rec, left_on=["gvkey_i", "permno_i"], right_on=["GVKEY", "LPERMNO"],
                    how="inner"))
    q = q[(q["mo"] >= q["m0"]) & (q["mo"] <= q["m1"])]
    t6 = pd.Series(pd.NA, index=link.index, dtype="boolean")
    t6[hp] = False
    t6.loc[q["index"].unique()] = True
    link["t6_gvkey_permno"] = t6

    # ------------------------------------------------------------- tests
    def eq(a, b):
        r = pd.Series(pd.NA, index=link.index, dtype="boolean")
        ok = link[a].notna() & link[b].notna()
        r[ok] = (link.loc[ok, a].values == link.loc[ok, b].values)
        return r

    link["t2_cusip6_contemp"] = eq("fisd_c6", "crsp_c6")
    link["t3_cusip6_header"] = eq("fisd_c6", "crsp_hdr_c6")
    link["t4_sic2"] = eq("fisd_sic2", "crsp_sic2")
    link["t5_gvkey_cusip6"] = eq("fisd_c6", "ccm_c6")
    link["t7_crsp_month_exists"] = link["_crsp"].eq("both")
    link["finsub"] = (link["fin_name"].fillna(False)
                      & link["fisd_sic2"].between(60, 67).fillna(False)
                      & ~link["crsp_sic2"].between(60, 67).fillna(False))

    indep = link["t1_independent"]
    auth = (link["t1_authority"].fillna(False) | link["t1b_permco"].fillna(False)) & indep
    auth_def = link["t1_authority"].notna() & indep
    c6_hit = link["t2_cusip6_contemp"].fillna(False) | link["t3_cusip6_header"].fillna(False)
    c6_both = link["fisd_c6"].notna() & (link["crsp_c6"].notna() | link["crsp_hdr_c6"].notna())
    sic_ok = link["t4_sic2"].fillna(False)

    verdict = pd.Series("NO_TEST", index=link.index, dtype=object)
    basis = pd.Series("none", index=link.index, dtype=object)
    sel = ~auth_def & ~c6_both & sic_ok
    verdict[sel], basis[sel] = "PASS", "sic2"
    sel = ~auth_def & c6_both & ~c6_hit
    verdict[sel], basis[sel] = "SUSPECT", "cusip6 mismatch, no authority"
    sel = ~auth_def & c6_hit
    verdict[sel], basis[sel] = "PASS", "cusip6"
    sel = auth_def & ~auth
    verdict[sel], basis[sel] = "FAIL", "WRDS link names a different firm"
    sel = auth_def & auth
    verdict[sel], basis[sel] = "PASS", "WRDS link agrees"
    circ = ~indep & link["permno_i"].notna()
    basis[circ] = basis[circ] + "; T1 not used, the WRDS link is part of this link's evidence"
    # A documented override is decided by its own evidence, not by the WRDS link: its own
    # verdict, never FAIL; the basis keeps what the tests found.
    ovr = link["from_override"] & link["permno_i"].notna()
    n_ovr_fail = int((ovr & (verdict == "FAIL")).sum())
    basis[ovr] = "documented override (docs/link_overrides.csv); tests: " + basis[ovr]
    verdict[ovr] = "OVERRIDE (documented)"
    sel = link["permno_i"].isna()
    verdict[sel], basis[sel] = "NO_LINK", "no permno"
    link["verdict"], link["basis"] = pd.Categorical(verdict), pd.Categorical(basis)

    # -------------------------------------------------------------- report
    print("\n" + "=" * 74)
    print("VERDICT, all bond-months")
    v = link["verdict"].value_counts()
    LABEL = {"SUSPECT": "parent link, unadjudicated (SUSPECT)",
             "FAIL": "WRDS bond link disagrees (FAIL; not a source of the link)"}
    for k in ["PASS", "OVERRIDE (documented)", "SUSPECT", "FAIL", "NO_TEST", "NO_LINK"]:
        print(f"  {LABEL.get(k, k):<36}{v.get(k,0):>12,}{100*v.get(k,0)/n0:>8.2f}%")
    print(f"  overridden bond-months (OVERRIDE, not counted as FAIL): {int(v.get('OVERRIDE (documented)', 0)):,}; "
          f"of them the WRDS link disagrees on {n_ovr_fail:,}")

    L = link[link["permno_i"].notna()]
    print(f"\nof the {len(L):,} bond-months that HAVE a permno:")
    v2 = L["verdict"].value_counts()
    for k in ["PASS", "OVERRIDE (documented)", "SUSPECT", "FAIL", "NO_TEST"]:
        print(f"  {LABEL.get(k, k):<36}{v2.get(k,0):>12,}{100*v2.get(k,0)/len(L):>8.2f}%")

    print("\ndecided on:")
    print((L["basis"].value_counts().to_frame("n")
           .assign(pct=lambda d: (100*d.n/len(L)).round(2))).to_string())

    print("\nWHERE THE AUTHORITY SPEAKS (the informative subset; rows where the WRDS link is\n"
          "part of the link's own evidence, source bondcrsp or vendors_agree, are left out):")
    A = L[L["t1_authority"].notna() & L["t1_independent"]]
    print(f"  {len(A):,} bond-months, {100*len(A)/len(L):.1f}% of linked rows")
    print(f"  our permno is the WRDS permno          {100*A['t1_authority'].fillna(False).mean():6.2f}%")
    print(f"  ... or at least the same CRSP permco   {100*(A['t1_authority'].fillna(False)|A['t1b_permco'].fillna(False)).mean():6.2f}%")
    print(f"  of those agreeing rows, CUSIP6 differs {100*(A[A['t1_authority'].fillna(False)]['t2_cusip6_contemp'].fillna(False)==False).mean():6.2f}%"
          "   <- financing subsidiaries, correctly linked")

    print("\nindividual tests, pass rate among rows where the test is defined:")
    for t in ["t1_authority", "t1b_permco", "t2_cusip6_contemp", "t3_cusip6_header",
              "t4_sic2", "t5_gvkey_cusip6", "t6_gvkey_permno"]:
        s = link[t].astype("boolean")
        if t in ("t1_authority", "t1b_permco"):   # independent rows only
            s = s.where(link["t1_independent"], pd.NA)
        d = int(s.notna().sum())
        print(f"  {t:<20}{100*s.sum()/d if d else float('nan'):6.2f}%   defined on {d:,} ({100*d/n0:5.1f}%)")
    print(f"  {'t7_crsp_month':<20}{100*L['t7_crsp_month_exists'].mean():6.2f}%   "
          "of linked rows have a CRSP row that month (any of the four files)")
    print(f"  T1 not used (the WRDS link is part of the link's evidence): "
          f"{int((~L['t1_independent']).sum()):,} linked bond-months")
    for src in NOT_INDEP:
        S = L[L["source"].astype("string") == src]
        if len(S):
            sv = S["verdict"].value_counts()
            print(f"    source {src}: {len(S):,} bond-months; T1 agrees (by construction) on "
                  f"{int(S['t1_authority'].fillna(False).sum()):,}; decided by CUSIP6/SIC: "
                  + ", ".join(f"{k} {n:,}" for k, n in sv.items() if n))
    print("  CRSP file of the linked rows' CRSP month: "
          + ", ".join(f"{k} {v:,}" for k, v in L["crsp_file"].value_counts().items()))

    print("\nby year, % of linked bond-months:")
    L = L.assign(yr=L["date"].dt.year)
    yt = (L.groupby("yr")["verdict"].value_counts(normalize=True).unstack(fill_value=0) * 100)
    yt.insert(0, "n", L.groupby("yr").size())
    print(yt.round(1).to_string())

    bad = link[link["verdict"] == "FAIL"]
    if len(bad):
        print(f"\ntop issuers where the WRDS bond link disagrees (FAIL, {len(bad):,} bond-months; "
              f"the WRDS link is ticker-built and is not a source of the link):")
        print(bad.groupby(["cusip_name", "fisd_c6", "crsp_hdr_c6"]).size()
                 .sort_values(ascending=False).head(15).to_string())
    sus = link[link["verdict"] == "SUSPECT"]
    if len(sus):
        print(f"\ntop 'parent link, unadjudicated' (SUSPECT) issuers ({len(sus):,} bond-months, "
              f"{100*sus['finsub'].mean():.1f}% look like financing arms):")
        print(sus.groupby(["cusip_name", "fisd_c6", "crsp_hdr_c6", "finsub"]).size()
                 .sort_values(ascending=False).head(15).to_string())

    cols = ["cusip", "date", "permno", "gvkey", "source", "verdict", "basis", "finsub",
            "fisd_c6", "crsp_c6", "crsp_hdr_c6", "ccm_c6", "fisd_sic2", "crsp_sic2",
            "t1_authority", "t1b_permco", "t2_cusip6_contemp", "t3_cusip6_header",
            "t4_sic2", "t5_gvkey_cusip6", "t6_gvkey_permno", "t7_crsp_month_exists",
            "t1_independent", "crsp_file", "crsp_sic_from_header"]
    link[cols].to_parquet(OUT, index=False, compression="zstd")
    print(f"\nwrote {OUT}  rows {len(link):,}")


if __name__ == "__main__":
    main()
