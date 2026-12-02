"""
Panel-wide option-adjusted spread and spread duration.

Drives reference_pipeline/oas_engine.py over every bond-month and produces the
four characteristics that depend on it: Spread (row 18), Duration (row 6),
Mom. 6m log(Spread) (row 25) and the numerator of Spread-to-D2D (row 26).

ONE TREE PER CURVE DATE. The adjusted panel yield is observed at sig_dt.
The default uses the last Liu-Wu curve available on or before that date,
with maturity and time to the first call measured from the same date.
The lattice is reused for bonds sharing a curve date. The explicit trade and
month_end modes are curve-date comparisons.

BULLETS TAKE THE CLOSED FORM. A bond with no embedded call has no optionality
to adjust for, so its OAS is exactly its z-spread and the lattice is not
needed. Self-test 1 in oas_engine.py proves the two coincide. Roughly a
quarter of the panel is non-callable, and skipping the lattice for those is
free accuracy as well as free time.

MARKET PRICE. Taken from the panel's own `ytm` column, converted to a clean
price on the bond's cash flows. The panel does not carry a price column, and
ytm is the quantity the vendor actually publishes.

Run:            python3 reference_pipeline/build_oas.py
Smoke test:     python3 reference_pipeline/build_oas.py --months 3
Coupon frequency refresh: re-solve only the bonds that do not pay
semi-annually inside the existing shards, then assemble the output:
                python3 reference_pipeline/build_oas.py --refresh-frequency --countries nonUSA
                python3 reference_pipeline/build_oas.py --refresh-frequency --countries USA
Out:            data/oas_chars.parquet  (cusip, date, oas, spread_dur, z_spread,
                                         call_value_bp, n_steps, callable)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import time
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from pathlib import Path
import sys

# run from the project root; the engine lives beside this file
sys.path.insert(0, str(Path(__file__).resolve().parent))
import oas_engine as oe

DATA = Path("data")
OUT = DATA / "oas_chars.parquet"
SHARDS = DATA / "_oas_shards"     # one parquet per month, so the run resumes
# The primary universe is every country of domicile.
# The US bond-months were solved first (45 minutes, shards in _oas_shards); the
# non-US bond-months are solved into their own shard set so that nothing is
# re-solved, and oas_chars.parquet is assembled from both sets. Pricing is bond
# by bond with fixed Hull-White parameters, so solving the two sets apart gives
# exactly the joint solution.
SHARDS_NONUS = DATA / "_oas_shards_nonus"
# The trade-date build writes its own shard folders, so the month-end shards above stay for comparison; the previous
# output file is copied to OUT_BACKUP before it is replaced.
CURVE_DATE = "signal"
SHARDS_SIGNAL = DATA / "_oas_shards_signal"
SHARDS_NONUS_SIGNAL = DATA / "_oas_shards_nonus_signal"
SHARDS_TD = DATA / "_oas_shards_td"
SHARDS_NONUS_TD = DATA / "_oas_shards_nonus_td"
OUT_BACKUP = DATA / "_build" / "oas_chars_before_2026-10-18.parquet"
MAX_YEARS = 30.0          # lattice horizon cap; longer bonds are truncated
N_BISECT = 30             # resolution 1.5e-9 on [-0.10, 1.50]
# --refresh-frequency copies every shard it rewrites here first.
BACKUP = DATA / "_build" / "oas_shards_before_2026-10-05"

# COUPON FREQUENCY. Each bond is priced at
# its own FISD interest_frequency where the meaning of the code is documented.
# The OSBAP data dictionary (data/trace-data-pipeline repo/stage0/
# DATA_DICTIONARY.md, line 113) says "1, 2, 4 and 12 are payments per year"
# and that 0 and 99 "are not counts". Every other value (0, 99, 13, 14, 15,
# 16, -1, missing) is not explained there, so those bonds are priced
# semi-annually; load_universe prints how many there are.
PAYMENTS_PER_YEAR = {"1": 1, "2": 2, "4": 4, "12": 12}
# Lattice step for each frequency, so that every coupon date is a lattice
# date. Annual coupon dates already fall on the half-year grid, so annual
# payers share the default half-year lattice with semi-annual payers.
LATTICE_DT = {1: oe.DT, 2: oe.DT, 4: 0.25, 12: 1.0 / 12.0}


def coupon_freq(code: pd.Series) -> pd.Series:
    """Coupons per year from FISD's interest_frequency code: 1, 2, 4 or 12,
    and 2 where the code is not one of those documented payment counts."""
    s = code.astype("string").str.strip().str.replace(r"\.0$", "", regex=True)
    return s.map(PAYMENTS_PER_YEAR).fillna(2).astype(int)


# The grammar of FISD's initial_call_data. Verified by counting the
# distinct normalised patterns on the 288,088 callable issues that carry text:
#   NC <date> DISCRETE QTR OPR @ PAR      68,245
#   NC <date> CONT @ PAR                  46,129
#   NC <date> DISCRETE ONCE OPR @ PAR     34,633
#   NC <date> DISCRETE QTR @ PAR          26,176
#   NC <date> DISCRETE MO @ PAR           16,087
#   NC <date> DISCRETE SEMI @ PAR         13,644
#   CC @ MAKE WHOLE                       12,227
#   ...
# NC <date> is "non-callable until <date>", so the date IS the first call date.
# 86.8% of callable issues with text begin with it. CC is "currently callable".
_NC_DATE = re.compile(r"\bNC\s+(\d{2}/\d{2}/\d{4})")
_ANY_DATE = re.compile(r"(\d{2}/\d{2}/\d{4})")


def _load_calls() -> pd.DataFrame:
    """
    First call date, strike and frequency per issue, PARSED from FISD: the
    schedule is in the text.

    Sources, in order of directness:
      1. `NC <date>` inside `initial_call_data`, which is the first call date,
         present on 86.8% of callable issues that carry text.
      2. any other explicit date in the text.
    `next_call_date` is not used: it is the next call as of the download date,
    a snapshot. What remains, and what is still priced as
    a bullet:
      - make-whole only, which is economically almost never called;
      - "@ PRICES", a declining strike schedule we do not reconstruct;
      - issues with no date anywhere.
    """
    r = pq.read_table(DATA / "FISD_Mergent" / "fisd_mergedredemption.parquet").to_pandas()
    cols = {c.lower(): c for c in r.columns}
    txt = r[cols["initial_call_data"]].astype("string").str.upper().fillna("")

    out = pd.DataFrame({"issue_id": r[cols["issue_id"]]})
    out["callable_flag"] = (r[cols["callable"]].astype("string").str.upper()
                            == "Y")
    out["make_whole"] = txt.str.contains("MAKE", regex=False)
    out["at_par"] = txt.str.contains("@ PAR", regex=False)
    out["at_prices"] = txt.str.contains("@ PRICES", regex=False)
    out["currently_callable"] = txt.str.startswith("CC")

    nc = txt.str.extract(_NC_DATE, expand=False)
    any_d = txt.str.extract(_ANY_DATE, expand=False)
    from_text = pd.to_datetime(nc.fillna(any_d), format="%m/%d/%Y",
                               errors="coerce")
    # The first call date comes from the initial call text only. FISD's
    # next_call_date is NOT used, not even as a fallback: it is the next call as
    # of the download date (a snapshot field, data/FISD_Mergent/README.md line
    # 72), so applying it to past months would use later information. An issue with no date in its text prices as a bullet.
    out["first_call_date"] = from_text

    # Call frequency, which decides whether the lattice may exercise at every
    # step or only on a schedule. CONT and MO are treated as every step, since
    # the lattice step is half a year and anything more frequent than that is
    # continuous at this resolution.
    freq = pd.Series("none", index=txt.index, dtype=object)
    freq[txt.str.contains("DISCRETE ANNUAL", regex=False)] = "annual"
    freq[txt.str.contains("DISCRETE SEMI", regex=False)] = "semi"
    freq[txt.str.contains("DISCRETE QTR", regex=False)] = "cont"
    freq[txt.str.contains("DISCRETE MO", regex=False)] = "cont"
    freq[txt.str.contains("CONT", regex=False)] = "cont"
    freq[txt.str.contains("DISCRETE ONCE", regex=False)] = "once"
    out["call_freq"] = freq

    out = out.drop_duplicates("issue_id")
    n_call = int(out.callable_flag.sum())
    print(f"FISD call schedule: {n_call:,} callable issues; first call date "
          f"parsed for {int(out.loc[out.callable_flag, 'first_call_date'].notna().sum()):,} "
          f"({100 * out.loc[out.callable_flag, 'first_call_date'].notna().mean():.1f}%)",
          flush=True)
    return out


def load_universe(countries: str = "USA") -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """The priceable bond-months with their call schedules, and the Liu-Wu
    curve by month. Factored out of main so that
    tools/oas_param_sensitivity.py can price a sample of the same universe
    under other Hull-White parameters."""
    p = pq.read_table(DATA / "main_panel_2025.parquet",
                      columns=["cusip", "date", "tmat", "ytm", "country", "dt_e", "sig_dt"]).to_pandas()
    p["date"] = pd.to_datetime(p["date"]) + pd.offsets.MonthEnd(0)
    p["cusip"] = p["cusip"].astype("string").str.strip().str.upper()
    # countries: "USA", "nonUSA" or "all" (see SHARDS_NONUS above)
    if countries == "USA":
        p = p[p["country"] == "USA"]
    elif countries == "nonUSA":
        p = p[p["country"] != "USA"]
    elif countries != "all":
        raise ValueError(f"countries must be USA, nonUSA or all, got {countries!r}")
    p = p[p["ytm"].notna() & p["tmat"].notna()]
    p = p[(p["tmat"] > 0.51) & (p["tmat"] <= 100)]

    fc = pq.read_table(DATA / "fisd_chars.parquet",
                       columns=["cusip", "date", "coupon", "interest_frequency"]).to_pandas()
    fc["date"] = pd.to_datetime(fc["date"]) + pd.offsets.MonthEnd(0)
    fc["cusip"] = fc["cusip"].astype("string").str.strip().str.upper()
    p = p.merge(fc, on=["cusip", "date"], how="left")
    p = p[p["coupon"].notna()]
    p["freq"] = coupon_freq(p["interest_frequency"])
    _code = p["interest_frequency"].astype("string").str.strip()
    _undoc = ~_code.isin(list(PAYMENTS_PER_YEAR)).fillna(False)
    print("coupons per year: "
          + "   ".join(f"{k}: {v:,}" for k, v in p["freq"].value_counts().sort_index().items())
          + f"   (priced semi-annual because the FISD code is not a payment count: "
          f"{int(_undoc.sum()):,}, codes {sorted(_code[_undoc].fillna('missing').unique().tolist())})",
          flush=True)

    iss = pq.read_table(DATA / "FISD_Mergent" / "fisd_mergedissue.parquet",
                        columns=["complete_cusip", "issue_id", "maturity"]).to_pandas()
    iss["cusip"] = iss["complete_cusip"].astype("string").str.strip().str.upper()
    p = p.merge(iss[["cusip", "issue_id", "maturity"]].drop_duplicates("cusip"), on="cusip", how="left")
    p = p.merge(_load_calls(), on="issue_id", how="left")
    for c in ("make_whole", "at_par", "at_prices"):
        p[c] = p[c].fillna(False)
    # Only "@ PAR" callables get the lattice. Everything else prices as a bullet.
    p["first_call_date"] = pd.to_datetime(p["first_call_date"], errors="coerce")
    # Years from the observation month to the first call, floored at zero for a
    # bond already past it. NaT means no schedule was found, so it prices as a
    # bullet rather than on a made-up convention.
    p["yrs_to_call"] = ((p["first_call_date"] - p["date"]).dt.days / 365.25)
    p["use_call"] = (p["at_par"] & ~p["make_whole"]
                     & p["first_call_date"].notna()
                     & (p["yrs_to_call"] < p["tmat"]))
    _cal = p["at_par"] & ~p["make_whole"]
    print(f"bond-months priceable {len(p):,}   at-par callable "
          f"{100*_cal.mean():5.2f}%   of those with a PARSED first call date "
          f"{100*p.loc[_cal, 'first_call_date'].notna().mean():5.2f}%   "
          f"lattice-callable {100*p.use_call.mean():5.2f}%   unparsable schedule "
          f"{100*(p.at_prices & ~p.at_par).mean():4.2f}%", flush=True)

    lw = pq.read_table(DATA / "liu_wu_yields.parquet").to_pandas()
    lw["date"] = pd.to_datetime(lw["date"])
    lw["m"] = lw["date"].dt.to_period("M")
    curve = (lw.sort_values("date").groupby("m").last()
               .drop(columns=["date"]))                     # last observation of the month
    ccols = [c for c in curve.columns if c.startswith("m")]
    print(f"Liu-Wu curve months {len(curve):,}  tenors {len(ccols)}", flush=True)

    return p, curve, ccols


def signal_cashflows(p: pd.DataFrame) -> pd.DataFrame:
    """Measure remaining maturity and the call schedule at the yield observation."""
    p = p.copy()
    signal = pd.to_datetime(p["sig_dt"])
    p["tmat"] = (pd.to_datetime(p["maturity"]) - signal).dt.days / 365.25
    p["yrs_to_call"] = (pd.to_datetime(p["first_call_date"]) - signal).dt.days / 365.25
    p["use_call"] = (p["at_par"] & ~p["make_whole"] & p["first_call_date"].notna()
                     & (p["yrs_to_call"] < p["tmat"]))
    return p[p["tmat"].gt(0.51) & p["tmat"].le(100)].copy()


def signal_date_curves(p: pd.DataFrame, ccols: list[str]) -> tuple[np.ndarray, pd.DataFrame, int]:
    """Pair the adjusted yield with the latest curve on or before its signal date.

    Missing signal dates or unavailable past curves make the observation
    unpriceable. A later curve is never substituted for one of these cases.
    """
    lw = pq.read_table(DATA / "liu_wu_yields.parquet", columns=["date", *ccols]).to_pandas()
    lw["date"] = pd.to_datetime(lw["date"])
    lw = lw.sort_values("date").set_index("date", verify_integrity=True)
    if lw.empty or lw.index.isna().any():
        raise ValueError("Treasury curve dates must be observed and nonempty")
    signal = pd.to_datetime(p["sig_dt"])
    month_end = pd.to_datetime(p["date"]) + pd.offsets.MonthEnd(0)
    if (signal > month_end).any():
        raise ValueError("A signal date falls after its formation month")
    loc = lw.index.searchsorted(signal, side="right") - 1
    usable = signal.notna().to_numpy() & (loc >= 0)
    chosen = pd.Series(pd.NaT, index=p.index, dtype="datetime64[ns]")
    chosen.loc[usable] = lw.index[loc[usable]].to_numpy()
    assert (chosen.loc[usable] <= signal.loc[usable]).all()
    return chosen.to_numpy(), lw, int((~usable).sum())


def signal_shard_manifest(shards: Path) -> dict:
    """Prevent an interrupted build from mixing inputs or pricing versions."""
    files = [Path(__file__), Path(oe.__file__), DATA / "main_panel_2025.parquet",
             DATA / "liu_wu_yields.parquet", DATA / "fisd_chars.parquet",
             DATA / "FISD_Mergent" / "fisd_mergedissue.parquet",
             DATA / "FISD_Mergent" / "fisd_mergedredemption.parquet"]
    hashes = {}
    for path in files:
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
        hashes[path.name] = digest.hexdigest()
    manifest = {"curve_date": "signal", "sha256": hashes}
    stamp = shards / "manifest.json"
    if stamp.exists():
        if json.loads(stamp.read_text()) != manifest:
            raise ValueError(f"Pricing inputs or code changed for {shards}. Use a fresh --scratch folder.")
    elif any(shards.glob("*.parquet")):
        raise ValueError(f"Signal-date shards in {shards} have no input manifest")
    else:
        shards.mkdir(parents=True, exist_ok=True)
        stamp.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def trade_date_curves(p: pd.DataFrame, ccols: list[str]) -> tuple[np.ndarray, pd.DataFrame, int]:
    """For every bond-month of `p`, the date of the last Liu-Wu curve observation on or before
    its end trade dt_e, and the daily curve matrix (rows: curve dates). A bond-month whose dt_e is missing, or whose
    last curve date before dt_e falls outside its own month, takes the month's last curve date, as the month-end build
    does; main() prints how many."""
    lw = pq.read_table(DATA / "liu_wu_yields.parquet").to_pandas()
    lw["date"] = pd.to_datetime(lw["date"])
    lw = lw.sort_values("date").reset_index(drop=True)
    dates = lw["date"].to_numpy()
    month_last = lw.groupby(lw["date"].dt.to_period("M"))["date"].max()
    dte = pd.to_datetime(p["dt_e"]).to_numpy()
    k = np.searchsorted(dates, dte, side="right") - 1
    cd = np.where(k >= 0, dates[np.clip(k, 0, None)], np.datetime64("NaT"))
    cd = pd.Series(pd.to_datetime(cd), index=p.index)
    mper = p["date"].dt.to_period("M")
    fallback = cd.isna() | (cd.dt.to_period("M") != mper)
    cd = cd.where(~fallback, mper.map(month_last))
    return cd.to_numpy(), lw.set_index("date")[ccols], int(fallback.sum())


def solve_month(d: pd.DataFrame, mo, cv: np.ndarray,
                a: float = oe.A_MEANREV, sigma: float = oe.SIGMA_SHORT,
                ns_half: int | None = None) -> pd.DataFrame:
    """Price one month's bonds `d` on the curve `cv`: OAS, spread duration and
    z-spread. `a` and `sigma` are the Hull-White parameters; the build uses
    the engine's defaults; tools/oas_param_sensitivity.py varies them on a sample.

    Each bond is priced at its own coupon frequency (column `freq`) on a
    lattice whose step is its coupon period (LATTICE_DT): half a year for
    annual and semi-annual payers, a quarter for quarterly payers, a month for
    monthly payers. One tree is built per step size. `ns_half` is the number
    of half-year steps; by default it covers the longest bond in `d`.
    --refresh-frequency re-solves a subset of a month and passes the value for
    the whole month, so that n_steps matches a full run. n_steps in the output
    counts steps of the bond's own lattice."""
    yrs = np.minimum(d["tmat"].to_numpy(float), MAX_YEARS)
    freq = d["freq"].to_numpy(int)
    dt_bond = np.array([LATTICE_DT[f] for f in freq], dtype=float)
    nb = len(d)
    oas, sd, zs = np.empty(nb), np.empty(nb), np.empty(nb)
    n_steps = np.empty(nb, dtype=np.int64)
    for dt in sorted(set(dt_bond.tolist()), reverse=True):
        m = dt_bond == dt
        if dt == oe.DT:
            ns = ns_half if ns_half is not None else int(np.ceil(yrs.max() / oe.DT))
        else:
            # the small tolerance stops 30 / (1/12) = 360.00000000000006 from
            # adding an empty step
            ns = int(np.ceil(yrs[m].max() / dt - 1e-9))
        oas[m], sd[m], zs[m] = _solve_lattice(d[m], yrs[m], freq[m], dt, ns, cv, a, sigma)
        n_steps[m] = ns

    uc = d["use_call"].to_numpy(bool)
    shard = pd.DataFrame({
        "cusip": d["cusip"].values, "date": mo,
        "oas": oas, "spread_dur": sd, "z_spread": zs,
        "call_value_bp": 1e4 * (zs - oas), "callable": uc, "n_steps": n_steps})
    return shard


def _solve_lattice(d: pd.DataFrame, yrs: np.ndarray, freq: np.ndarray, dt: float,
                   ns: int, cv: np.ndarray, a: float, sigma: float):
    """OAS, spread duration and z-spread of bonds `d` on one lattice of `ns`
    steps of `dt` years. Cash flows and the market price use each bond's own
    coupon frequency."""
    nb = len(d)
    cf = np.zeros((nb, ns))
    callp = np.full((nb, ns), np.inf)
    mkt = np.empty(nb)
    cpn = d["coupon"].to_numpy(float)
    uc = d["use_call"].to_numpy(bool)
    ytc = d["yrs_to_call"].to_numpy(float)
    cfr = d["call_freq"].to_numpy(object)
    ytm = d["ytm"].to_numpy(float)
    # call dates on this lattice: once a year, or twice a year
    annual_step = max(int(round(1.0 / dt)), 1)
    semi_step = max(int(round(0.5 / dt)), 1)
    # panel ytm is a decimal on this file; the median is checked below
    for i in range(nb):
        f = int(freq[i])
        t, c = oe.cashflows(cpn[i], yrs[i], freq=f)
        cf[i] = oe.to_step_grid(t, c, ns, dt)
        # The panel's ytm is compounded at the bond's own coupon frequency
        # (OSBAP prices with QuantLib, ql.Compounded at the bond's
        # InterestFrequency: stage1/helper_functions.py lines 108-121 and
        # 188-193), so the price is recovered at that same frequency.
        mkt[i] = oe.price_from_ytm(t, c, ytm[i], freq=f)
        if uc[i]:
            # FISD's own first call date, parsed from initial_call_data (never
            # next_call_date). A bond already past its first call
            # is callable from the next lattice step.
            first = max(int(math.ceil(max(ytc[i], 0.0) / dt)), 1)
            if first < ns:
                if cfr[i] == "once":
                    callp[i, first] = 100.0
                elif cfr[i] == "annual":
                    callp[i, first::annual_step] = 100.0
                elif cfr[i] == "semi":
                    callp[i, first::semi_step] = 100.0
                else:                      # cont, or unspecified
                    callp[i, first:] = 100.0

    tree = oe.HullWhiteTree(cv, ns, dt=dt, a=a, sigma=sigma)
    oas = oe.solve_oas(tree, cf, callp, mkt)
    sd = oe.spread_duration(tree, cf, callp, oas)
    # The z-spread is the same solve with the call removed. For a bond with no
    # call on the lattice the inputs are identical, so its OAS is reused and
    # only the callable bonds are solved again.
    zs = oas.copy()
    if uc.any():
        zs[uc] = oe.solve_oas(tree, cf[uc], np.full((int(uc.sum()), ns), np.inf), mkt[uc])
    return oas, sd, zs


def refresh_month(d: pd.DataFrame, mo, cv: np.ndarray,
                  shard_path: Path) -> tuple[pd.DataFrame, int]:
    """Re-solve, with the current code, only the bonds in `d` that do not pay
    semi-annually, and put their rows into the month's stored shard. Every
    other row is kept exactly as stored. Returns the new shard and the number
    of rows replaced."""
    old = pd.read_parquet(shard_path)
    same = (len(old) == len(d)) and bool(
        (old["cusip"].astype(str).to_numpy() == d["cusip"].astype(str).to_numpy()).all())
    if not same:
        raise SystemExit(f"{shard_path}: the stored shard does not hold the same "
                         f"bond-months, in the same order, as the current universe. "
                         f"Move this shard aside and solve the month with the normal build.")
    aff = (d["freq"] != 2).to_numpy()
    if not aff.any():
        return old, 0
    ns_half = int(np.ceil(np.minimum(d["tmat"].to_numpy(float), MAX_YEARS).max() / oe.DT))
    new = solve_month(d[aff], mo, cv, ns_half=ns_half)
    out = old.copy()
    for col in ("oas", "spread_dur", "z_spread", "call_value_bp", "callable", "n_steps"):
        out.loc[aff, col] = new[col].to_numpy()
    return out, int(aff.sum())


def refresh_shards(p: pd.DataFrame, curve: pd.DataFrame, ccols: list[str],
                   months: list, shards: Path, backup: Path) -> None:
    """--refresh-frequency: month by month, re-solve only the bonds that do not
    pay semi-annually inside the existing shards. A shard is copied to
    `backup` before it is rewritten, and a `<month>.done` file there marks the
    month finished, so a run that is stopped continues where it stopped. A
    month with no shard yet is left for the normal build, which uses the same
    code."""
    backup.mkdir(parents=True, exist_ok=True)
    todo = [m for m in months
            if not (backup / f"{pd.Timestamp(m):%Y%m}.done").exists()]
    print(f"refresh: months {len(months)}   already refreshed "
          f"{len(months) - len(todo)}   to do {len(todo)}   backup {backup}", flush=True)
    t0, n_rows, missing = time.time(), 0, []
    for k, mo in enumerate(todo, 1):
        name = f"{pd.Timestamp(mo):%Y%m}"
        f = shards / f"{name}.parquet"
        if not f.exists():
            missing.append(name)
            continue
        per = pd.Period(mo, freq="M")
        d = p[p["date"] == mo]
        if per not in curve.index or d.empty:
            continue
        cv = curve.loc[per, ccols].to_numpy(dtype=float)
        new, n = refresh_month(d, mo, cv, f)
        if n:
            if not (backup / f.name).exists():
                shutil.copy2(f, backup / f.name)
            tmp = f.with_suffix(".tmp")
            new.to_parquet(tmp, index=False, compression="zstd")
            os.replace(tmp, f)
        (backup / f"{name}.done").write_text(f"{n} bond-months re-solved\n")
        n_rows += n
        if k % 4 == 0 or k == len(todo):
            el = time.time() - t0
            print(f"  {k:>3}/{len(todo)}  {pd.Timestamp(mo):%Y-%m}  re-solved {n:,} "
                  f"of {len(d):,}  {el:6.1f}s elapsed, {el/k*len(todo)/60:5.1f} min "
                  f"projected", flush=True)
    print(f"refresh: {n_rows:,} bond-months re-solved", flush=True)
    if missing:
        print(f"refresh: {len(missing)} months have no shard yet and were left for "
              f"the normal build: {missing[:5]}", flush=True)


def assemble_shards(shards: Path, other: Path, want: list[str]) -> pd.DataFrame:
    """The output table from BOTH shard sets: every month in `want` from `shards`,
    plus whatever `other` holds. A month absent from the other set is not an error
    (a month with no bond of that kind); a bond-month present in both sets is,
    because the two sets partition the panel by country."""
    other_files = sorted(other.glob("*.parquet")) if other.exists() else []
    print(f"assembling {len(want)} months of {shards.name} with "
          f"{len(other_files)} months from {other.name}", flush=True)
    res = pd.concat([pd.read_parquet(shards / f"{n}.parquet") for n in want]
                    + [pd.read_parquet(f) for f in other_files], ignore_index=True)
    dup = res.duplicated(["cusip", "date"])
    assert not dup.any(), f"{int(dup.sum())} bond-months are in both shard sets"
    return res


def solve_month_trade(d: pd.DataFrame, mo, daily: pd.DataFrame) -> pd.DataFrame:
    """Price the month's bonds `d` (with column curve_date from trade_date_curves) each on the curve of
    its own curve date: one lattice per curve date, the shard keeping every bond's curve date. Tested by
    tests/test_oas_trade_date_curve_2026_10_18.py against pricing each bond alone on its own date's curve."""
    parts = []
    for cdt, dg in d.groupby("curve_date", sort=True):
        cvg = daily.loc[cdt].to_numpy(dtype=float)
        parts.append(solve_month(dg, mo, cvg).assign(curve_date=cdt))
    return pd.concat(parts, ignore_index=True)


def main(max_months: int | None = None, countries: str = "USA",
         refresh_frequency: bool = False, scratch: Path | None = None, curve_date: str = CURVE_DATE) -> None:
    shards_us, shards_non, out_path, backup = SHARDS, SHARDS_NONUS, OUT, BACKUP
    if curve_date in ("trade", "signal"):
        if refresh_frequency:
            raise SystemExit("--refresh-frequency applies to the month-end shards only (--curve-date month_end)")
        shards_us, shards_non = SHARDS_TD, SHARDS_NONUS_TD
        if curve_date == "signal":
            shards_us, shards_non = SHARDS_SIGNAL, SHARDS_NONUS_SIGNAL
    if scratch is not None:       # a test run that leaves data/ untouched
        shards_us, shards_non = scratch / shards_us.name, scratch / shards_non.name
        out_path, backup = scratch / OUT.name, scratch / BACKUP.name
    shards = shards_us if countries == "USA" else shards_non
    if countries == "all":
        raise SystemExit("solve the two sets separately: --countries USA, then --countries nonUSA")
    p, curve, ccols = load_universe(countries)
    if curve_date == "signal":
        p["curve_date"], daily, missing = signal_date_curves(p, ccols)
        print(f"curve dated on or before the adjusted yield's sig_dt; {missing:,} unpriceable date rows", flush=True)
        p = signal_cashflows(p.dropna(subset=["curve_date"]))
        if p.empty:
            raise ValueError("No bonds have valid signal dates, past curves and maturity dates")
        stamp = signal_shard_manifest(shards)
        other_shards = shards_non if countries == "USA" else shards_us
        if other_shards.exists():
            other_stamp = other_shards / "manifest.json"
            if not other_stamp.exists() or json.loads(other_stamp.read_text()) != stamp:
                raise ValueError("The two country shard sets have different signal-date input manifests")
    if curve_date == "trade":
        p["curve_date"], daily, n_fb = trade_date_curves(p, ccols)
        same = (p["curve_date"].dt.to_period("M") == p["date"].dt.to_period("M")).mean()
        print(f"curve of the end-trade date: {len(p):,} bond-months, month-end curve kept for {n_fb:,} "
              f"(no dt_e or no curve date in the month); curve date inside the month {100*same:.2f}%", flush=True)
    months = sorted(p["date"].unique())
    if max_months:
        months = months[:max_months]

    # RESUMABLE. Each month is written to its own shard as soon as it is solved,
    # and a month that already has a shard is skipped. A run that is interrupted
    # (or that hits a shell time limit) loses at most one month, and the final
    # file is only written once every month in the list has a shard. Before this,
    # a partial run silently replaced a complete oas_chars.parquet with a
    # fragment, which is how a six-month smoke test destroyed a 57-minute build.
    shards.mkdir(exist_ok=True)
    if refresh_frequency:
        refresh_shards(p, curve, ccols, months, shards, backup / shards.name)
        todo = []
    else:
        todo = [m for m in months
                if not (shards / f"{pd.Timestamp(m):%Y%m}.parquet").exists()]
        print(f"months total {len(months)}   already solved "
              f"{len(months) - len(todo)}   to do {len(todo)}", flush=True)

    rows, t0 = [], time.time()
    for k, mo in enumerate(todo, 1):
        per = pd.Period(mo, freq="M")
        if curve_date == "month_end" and per not in curve.index:
            continue
        d = p[p["date"] == mo]
        if d.empty:
            continue
        if curve_date in ("trade", "signal"):
            shard = solve_month_trade(d, mo, daily)
            if curve_date == "signal":
                shard = shard.merge(d[["cusip", "date", "sig_dt"]], on=["cusip", "date"], validate="one_to_one")
        else:
            cv = curve.loc[per, ccols].to_numpy(dtype=float)
            shard = solve_month(d, mo, cv)
        shard.to_parquet(shards / f"{pd.Timestamp(mo):%Y%m}.parquet",
                         index=False, compression="zstd")
        rows.append(shard)
        if k % 4 == 0 or k == len(todo):
            el = time.time() - t0
            print(f"  {k:>3}/{len(todo)}  {pd.Timestamp(mo):%Y-%m}  n={len(d):,}  "
                  f"{el:6.1f}s elapsed, {el/k*len(todo)/60:5.1f} min projected",
                  flush=True)

    have = {f.stem for f in shards.glob("*.parquet")}
    want = {f"{pd.Timestamp(m):%Y%m}" for m in months}
    if not want <= have:          # every requested month must be solved
        print(f"\nINCOMPLETE: {len(want - have)} months still to solve. "
              f"Run the same command again to continue; nothing was overwritten.",
              flush=True)
        return
    if curve_date in ("trade", "signal") and countries != "USA":
        # the output is assembled by the USA run, after this one, so it never holds one country set only
        print("nonUSA shards complete; run --countries USA next, which assembles data/oas_chars.parquet", flush=True)
        return
    other = shards_non if countries == "USA" else shards_us
    res = assemble_shards(shards, other, sorted(want))
    if curve_date == "signal":
        if not (res["curve_date"].notna() & res["sig_dt"].notna() & (res["curve_date"] <= res["sig_dt"])).all():
            raise ValueError("Signal-date output has an unavailable or future Treasury curve")
    res["oas"] = res["oas"].where(res["oas"].between(-0.05, 1.40))
    res["spread_dur"] = res["spread_dur"].where(res["spread_dur"].between(0, 40))
    print(f"\nsolved {len(res):,} bond-months", flush=True)
    print(res[["oas", "z_spread", "spread_dur", "call_value_bp"]]
          .describe().T[["mean", "25%", "50%", "75%"]].round(4).to_string(), flush=True)
    c = res[res["callable"]]
    print(f"\ncallables: median call value {c['call_value_bp'].median():.1f} bp, "
          f"median OAS {1e4*c['oas'].median():.1f} bp against z-spread "
          f"{1e4*c['z_spread'].median():.1f} bp", flush=True)
    if max_months:
        print(f"test run (--max-months {max_months}): {out_path} not overwritten", flush=True)
        return
    if out_path == OUT and OUT.exists() and not OUT_BACKUP.exists():
        shutil.copy2(OUT, OUT_BACKUP)
        print(f"copied the previous {OUT} to {OUT_BACKUP}", flush=True)
    res.to_parquet(out_path, index=False, compression="zstd")
    print(f"wrote {out_path}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--months", type=int, default=None,
                    help="Smoke-test on the first N months only.")
    ap.add_argument("--countries", choices=["USA", "nonUSA"], default="USA",
                    help="Which bond-months to solve. USA shards are in "
                         "data/_oas_shards, nonUSA in data/_oas_shards_nonus; the output "
                         "file is assembled from both sets.")
    ap.add_argument("--refresh-frequency", action="store_true",
                    help="Re-solve only the bonds that do not pay semi-annually "
                         "inside the existing shards (each rewritten shard is "
                         "copied first to data/_build/oas_shards_before_2026-10-05/), "
                         "then assemble the output file as the normal build does.")
    ap.add_argument("--scratch", type=Path, default=None,
                    help="Test folder: read and write the shards, the backup and "
                         "oas_chars.parquet under this folder instead of data/.")
    ap.add_argument("--curve-date", choices=["signal", "trade", "month_end"], default=CURVE_DATE,
                    help="Default signal uses the curve on or before sig_dt, the adjusted yield observation date. "
                         "trade and month_end retain the earlier comparison builds.")
    a = ap.parse_args()
    main(a.months, a.countries, a.refresh_frequency, a.scratch, a.curve_date)
