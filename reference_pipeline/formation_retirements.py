"""End-of-formation tradability from dated evidence of issue-wide retirement."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NOTICES = ROOT / "data/formation_retirement_notices.csv"
SESSIONS = ROOT / "data/CRSP Daily Stock Market Indexes (NYSE:AMEX:NASDAQ:ARCA).csv"


def mark_retirements(formation, notices, sessions):
    """Retain the lock-out snapshot. Add a separate flag for the last formation session."""
    if notices.cusip.duplicated().any() or notices[["cusip", "public_date", "effective_date"]].isna().any().any():
        raise ValueError("each final retirement needs one identified issue and both dates")
    if not notices.cusip.str.fullmatch("[A-Z0-9]{9}").all():
        raise ValueError("invalid security identifier in final retirement data")
    session = pd.DatetimeIndex(pd.to_datetime(sessions, errors="raise")).normalize()
    if session.hasnans or not session.is_unique or not session.is_monotonic_increasing:
        raise ValueError("invalid study trading calendar")
    last_open = pd.Series(session, index=session.to_period("M")).groupby(level=0).max()
    cutoff = pd.to_datetime(formation.fdate, errors="raise").dt.to_period("M").map(last_open)
    if cutoff.isna().any():
        raise ValueError("trading calendar does not cover all formation months")
    rows = notices.set_index("cusip")
    public = formation.cusip.map(pd.to_datetime(rows.public_date, errors="raise"))
    effective = formation.cusip.map(pd.to_datetime(rows.effective_date, errors="raise"))
    # Date-only publication on the last trading day could have been after the close.
    # A previously announced, completed full redemption can take effect on that day.
    return formation.assign(retired_at_formation=public.lt(cutoff) & effective.le(cutoff))


def with_retirements(formation):
    notices = pd.read_csv(NOTICES, dtype={"cusip": "string"})
    sessions = pd.read_csv(SESSIONS, usecols=["dlycaldt"]).dlycaldt
    return mark_retirements(formation, notices, sessions)
