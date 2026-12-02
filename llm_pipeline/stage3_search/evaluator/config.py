"""Fixed settings of the Stage 3 bond evaluator. Each constant names the protocol page that fixes it
(output/pdf/Stage_3_experimental_protocol_v4_6_consolidated_2026-11-25.pdf)."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

EVALUATOR_NAME = "stage3-bond-evaluator"
EVALUATOR_RELEASE = "0.4.0"                      # raised by hand when a rule changes; the cache namespace also holds the code hash

ROOT = Path(__file__).resolve().parents[3]       # the project root
HERE = Path(__file__).resolve().parent
V46 = HERE.parent / "v46"

# ---- inputs (page 15: project records; the handoff of 25 Nov names the two prepared files)
PANEL_RANKED = "results/reference_run_full_prepared_panel.parquet"       # ranked characteristics, returns, divisor, month index
PANEL_UNRANKED = "results/reference_run_full_prepared_unranked.parquet"  # the same rows before ranking (raw lagged values)
REFERENCE_MONTHLY = "results/reference_run_full_winfac_monthly.csv"      # unsmoothed K=5 reference series (validation only)

# ---- the reference these calculations were validated against (handoff item 1). The evaluator imports none of these files;
#      the tests import utils.py and stop if its fingerprint differs.
REFERENCE_SHA256 = {
    "reference_pipeline/pipeline.py": "471ddaa928f69f65649493fbd8318fcbda0b34ec761c23dc0f668c303f8fde40",
    "reference_pipeline/utils.py": "d8d2eee0090c808597f31775cfd888ae59b750bd56be32aa347b3a8f0b39dd2c",
}

# ---- model (pages 2, 14)
N_CHARACTERISTICS = 29
N_INIT = 36                 # first fit uses 36 earlier months (page 2)
ROLLING_MONTHS = 60         # rolling branch: at most the latest 60 earlier months (page 2)
ALS_TOL = 1e-4              # page 14
ALS_MAX_ITER = 2000         # page 14: at most 2,000 updates per monthly fit (the reference loop allowed a 2,001st; assignment of 26 Nov)
DTS_FACTOR = 4.25           # page 2
DTS_FLOOR = 0.25            # page 2
VOL_FLOOR = 0.01            # page 2
Z_CLIP = (1.0, 99.0)        # page 2: monthly 1st and 99th percentiles
Z_PERCENTILE_METHOD = "linear"   # page 2 "using linear interpolation"; numpy's method of that name (decision to confirm)

# ---- portfolios and score (pages 3 to 7)
RECENT_MONTHS = 36          # "Recent" history (page 3)
TARGET_VOL = 0.01           # tangency: 1% monthly predicted volatility (page 5)
COST_RATE = 0.00189         # per dollar traded (page 7)
FLAT_RELATIVE_RANGE = 1e-12  # numerical tolerance (decision Z1: B, 26 Nov 2026): a series is flat, that is without dispersion, when
                             # its largest minus its smallest value is at most 1e-12 times its largest absolute value. The
                             # computed standard deviation of such a series is rounding or summation noise, not risk.
PRIVATE_SERIES_TOL = 1e-9   # stored unrounded scores and monthly series of two computations of one setting agree within this
                            # (relative and absolute); the public six-decimal score, the error code and the key must be identical
PINV_RANGE_TOL = 1e-10      # singular covariance only: |S S+ m| <= this x |m| counts as zero predicted variance (numerical guard)
ENTRY = {"one_tenth": 10.0, "one_fifth": 20.0, "one_third": 100.0 / 3.0}   # percentile points at each end (page 3)
MEAN_RECENT_WEIGHT = {"full": 0.0, "half_blend": 0.5, "recent_36": 1.0}    # page 3

ERRORS = ("FIT_FAILED", "PORTFOLIO_FAILED", "UNDEFINED_SCORE")              # page 9; the runner owns INVALID_CONFIGURATION


@dataclass(frozen=True)
class Calendar:
    """Month positions in the panel (0 = first panel month). Page 6.
    Books are formed for positions first_book .. last_book. Scores use first_scored .. last_scored. The trade from a book to
    the next one is charged to the earlier month, so last_scored needs the book of last_scored + 1."""
    first_month: str = "2003-08"
    n_init: int = N_INIT
    warmup: int = 12            # unscored forecasts, Aug 2006 to Jul 2007
    scored: int = 76            # Aug 2007 to Nov 2013
    # one more month (Dec 2013) is read for its book only; its return is never used

    @property
    def first_book(self): return self.n_init
    @property
    def first_scored(self): return self.n_init + self.warmup
    @property
    def last_scored(self): return self.first_scored + self.scored - 1
    @property
    def last_book(self): return self.last_scored + 1
    @property
    def n_months(self): return self.last_book + 1


SEARCH = Calendar()         # 36 + 12 + 76 + 1 = 125 panel months, August 2003 to December 2013
SEARCH_LAST_MONTH = "2013-12"
# The later evaluation (January 2014 to August 2020, page 6) is sealed: interface.py reads no row after SEARCH_LAST_MONTH.

def environment() -> dict:
    """What the cache namespaces pin of the machine and its numerical software (assignment of 26 Nov, item 4)."""
    import platform, sys
    import numpy, pandas
    return {"system": platform.system(), "machine": platform.machine(), "python": sys.version.split()[0],
            "numpy": numpy.__version__, "pandas": pandas.__version__}


SOURCE_FILES = ("config.py", "data.py", "als.py", "model.py", "portfolio.py", "interface.py", "catalogue.py")
MODEL_SOURCE_FILES = ("config.py", "data.py", "als.py", "model.py")     # what a monthly fit depends on


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def code_fingerprint(files=SOURCE_FILES) -> str:
    h = hashlib.sha256()
    for name in files:
        h.update(name.encode()); h.update(b"\0"); h.update((HERE / name).read_bytes()); h.update(b"\0")
    return h.hexdigest()
