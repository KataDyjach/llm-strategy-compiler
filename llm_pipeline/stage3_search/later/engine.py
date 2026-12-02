"""Researcher-side replay of locked configurations across the January 2014–August 2020 holdout.

Every fit uses months strictly earlier than its forecast. Target memberships and dollar
holdings are replayed continuously from the first August 2006 book. No optimizer or
search-cache connection is used. Monetary quantities are per dollar of fixed capital.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from llm_pipeline.stage3_search.evaluator import als, catalogue, config as C, data, model, portfolio as P


# Skip 12 warm-up books, 76 search returns and the December 2013 bridge in later summaries.
LATER = C.Calendar(warmup=C.SEARCH.warmup + C.SEARCH.scored + 1, scored=80)
MONTHS = pd.period_range(LATER.first_month, periods=LATER.n_months, freq="M")


def load_later_panel(project_root: Path) -> data.Panel:
    """Read the two prepared Oracle 1 files for an already locked, authorized later replay.

    Read September 2020 features alone. The other ranked-file projection includes returns
    through August. Parquet may scan row groups spanning both months; the September
    return is never delivered to the evaluator. Eligibility retains the prepared keys.
    """
    root = Path(project_root)
    ranked_path = root / C.PANEL_RANKED
    raw_path = root / C.PANEL_UNRANKED
    first = MONTHS[0].start_time
    terminal = MONTHS[-1].start_time
    end = (MONTHS[-1] + 1).start_time
    raw = pd.read_parquet(raw_path, filters=[("date", ">=", first), ("date", "<", end)])
    chars = [col for col in raw.columns if col not in ("cusip", "date")]
    columns = ["cusip", "date", *chars, "scale_den"]
    historical = pd.read_parquet(
        ranked_path, columns=[*columns, "r_exc"],
        filters=[("date", ">=", first), ("date", "<", terminal)],
    )
    boundary = pd.read_parquet(
        ranked_path, columns=columns, filters=[("date", ">=", terminal), ("date", "<", end)]
    )
    boundary["r_exc"] = np.nan
    fingerprint = {
        "ranked_sha256": C.sha256_file(ranked_path),
        "unranked_sha256": C.sha256_file(raw_path),
        "first_month": str(MONTHS[0]),
        "last_month": str(MONTHS[-1]),
        "return_hidden_from": str(MONTHS[-1]),
    }
    return data.build_panel(pd.concat([historical, boundary], ignore_index=True), raw, LATER,
                            seal_last=True, fingerprint=fingerprint)


class LaterReplay:
    """Reuse monthly fits across configurations on one panel, exclusively in this process."""

    def __init__(self, panel: data.Panel):
        if not panel.months.equals(MONTHS) or panel.sealed_from != LATER.last_book:
            raise ValueError("Later replay requires August 2003–September 2020, with the last return sealed")
        if not np.isnan(panel.r_exc[panel.rows(LATER.last_book)]).all():
            raise ValueError("September 2020 realized returns must be sealed")
        self.panel = panel
        # A cache belongs to this panel and its lifetime; a fit from another panel cannot enter.
        self._fits = lru_cache(maxsize=8)(self._fit_path)

    def _fit_path(self, path, last_book):
        fits = {}
        previous = None
        for t in range(LATER.first_book, last_book + 1):
            try:
                previous = model.fit_month(self.panel, path, t, previous)
            except als.FitFailed as exc:
                raise als.FitFailed(f"{self.panel.months[t]}: {exc}") from exc
            fits[t] = previous
        return fits

    def _account(self, strategy, cfg, calendar):
        path = model.ModelPath.of(cfg)
        fits = self._fits(path, calendar.last_book)
        if strategy == "spread":
            targets = P.spread_targets(self.panel, fits, path, calendar, cfg["factor_mean"],
                                       cfg["entry_fraction"], cfg["leg_weights"], cfg["retention_buffer"])
        else:
            targets = P.tangency_targets(self.panel, fits, path, calendar, cfg["factor_mean"],
                                         cfg["covariance_history"], cfg["covariance_estimator"])
        return P.account(self.panel, targets, cfg["smoothing"], keep_holdings=True)

    def evaluate(self, strategy, config):
        cfg = catalogue.canonical(strategy, config)
        try:
            account, holdings = self._account(strategy, cfg, LATER)
        except (als.FitFailed, P.PortfolioFailed) as exc:
            error = "FIT_FAILED" if isinstance(exc, als.FitFailed) else "PORTFOLIO_FAILED"
            result = {"rows": [], "search_rows": [], "search_score_millionths": None, "error": error, "detail": str(exc)}
            # A later-only failure must not invalidate a successful historical selection.
            try:
                account, holdings = self._account(strategy, cfg, C.SEARCH)
            except (als.FitFailed, P.PortfolioFailed):
                return result
            search_mask = P.scored(account, C.SEARCH)
            result.update(search_rows=_rows(account, holdings, search_mask),
                          search_score_millionths=_search_score(account.net[search_mask]))
            return result

        search_mask = P.scored(account, C.SEARCH)
        later_mask = P.scored(account, LATER)
        search_rows = _rows(account, holdings, search_mask)
        rows = _rows(account, holdings, later_mask)
        result = {"rows": rows, "search_rows": search_rows, "search_score_millionths": _search_score(account.net[search_mask]),
                  "error": None, "detail": None}
        try:
            P.sharpe(account.net[later_mask])
        except P.UndefinedScore as exc:
            result.update(error="UNDEFINED_SCORE", detail=str(exc))
        return result


def _search_score(net_returns):
    try:
        return P.millionths(P.sharpe(net_returns))
    except P.UndefinedScore:
        return None


def _rows(account, holdings, mask):
    rows = []
    turnover = account.turnover
    for i in np.flatnonzero(mask):
        t, ids, dollars = holdings[i]
        if t != account.t[i]:
            raise ValueError("Monthly holdings are misaligned with the financial account")
        exposure = float(account.exposure[i])
        absolute = np.abs(dollars)
        n_held = int(np.count_nonzero(dollars))
        shares = absolute / exposure if exposure > 0 else None
        rows.append({
            "month": str(MONTHS[t]), "gross": float(account.gross[i]), "net": float(account.net[i]),
            "trade": float(account.trade[i]), "cost": float(C.COST_RATE * account.trade[i]),
            "trade_scaled": float(account.trade_scaled[i]), "exposure": exposure,
            "turnover": float(turnover[i]) if exposure > 0 else None,
            "n_eligible": len(ids), "n_held": n_held, "held_fraction": n_held / len(ids),
            "concentration": float(shares.max()) if shares is not None else None,
            "holding_hhi": float(shares @ shares) if shares is not None else None,
        })
    return rows


def evaluate_later(panel, strategy, config, *, replay=None):
    """Replay one financial selection; callers processing several can supply one shared LaterReplay."""
    if replay is None:
        replay = LaterReplay(panel)
    if replay.panel is not panel:
        raise ValueError("The supplied replay belongs to another panel")
    return replay.evaluate(strategy, config)
