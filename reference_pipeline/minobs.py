"""
Minimum-observation package for the four characteristics whose window runs
over TRACE bond returns (rows 24, 27, 28, 29).

The four move the sample start together, so they are set together, from ONE
switch, so that a comparison run cannot change one of them and forget another.

  B  (PRIMARY): 12 on all four. The panel
     builders' own convention for rolling signals is a 36-month window with a
     minimum of 12 (OSBAP Stage 2 dictionary, line 108), and twelve TRACE
     returns exist at July 2003, so the estimation sample starts in August
     2003, the KP2022 window exactly, first out-of-sample month August 2006.
  A  (comparison): KPP's one stated minimum, 24 of 36 for Value-at-risk,
     carried to skewness and VIX beta; volatility stays 12 of 24 because 24
     would be the full window. Sample starts August 2004.
  C  (not used by any run): VIX beta 36 of 60; its sample starts October
     2005.

Select with the environment variable MINOBS_PACKAGE (B, A or C) before
running build_monthly_chars.py and build_vix_beta.py, e.g.
    MINOBS_PACKAGE=A python3 reference_pipeline/build_monthly_chars.py
and before running pipeline.py, which then reads the _pkgA files.
"""
from __future__ import annotations
import os

PACKAGES = {
    "B": {"vol": 12, "skew": 12, "var": 12, "vix": 12},
    "A": {"vol": 12, "skew": 24, "var": 24, "vix": 24},
    "C": {"vol": 12, "skew": 24, "var": 24, "vix": 36},
}
PACKAGE = os.environ.get("MINOBS_PACKAGE", "B").upper()
if PACKAGE not in PACKAGES:
    raise SystemExit(f"MINOBS_PACKAGE must be one of {sorted(PACKAGES)}, got {PACKAGE!r}")
MIN = PACKAGES[PACKAGE]
WINDOWS = {"vol": 24, "skew": 60, "var": 36, "vix": 60}

# The primary package writes the plain file names the manifest declares
# (monthly_window_chars.parquet, vix_beta.parquet). Any other package writes
# and reads "_pkgX" copies, so a comparison run can never overwrite the primary
# build, and the two can sit on disk side by side.
PRIMARY = "B"
SUFFIX = "" if PACKAGE == PRIMARY else f"_pkg{PACKAGE}"


# The only two files whose contents depend on the package.
PACKAGE_FILES = ("monthly_window_chars.parquet", "vix_beta.parquet")


def package_file(fname: str) -> str:
    """monthly_window_chars.parquet -> monthly_window_chars_pkgA.parquet under A.

    Any other file name is returned unchanged: the accounting, equity, FISD,
    OAS, derived-spread and momentum-derived files do not depend on the
    package."""
    if fname not in PACKAGE_FILES:
        return fname
    stem, dot, ext = fname.rpartition(".")
    return f"{stem}{SUFFIX}.{ext}" if dot else fname + SUFFIX


def describe() -> str:
    return (f"minimum-observation package {PACKAGE}: "
            + ", ".join(f"{k} {MIN[k]} of {WINDOWS[k]}" for k in ("vol", "skew", "var", "vix")))
