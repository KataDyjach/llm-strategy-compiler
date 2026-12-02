"""Stage 2 Oracle 1. Predict every formation-eligible bond, then account for its payoff."""
from __future__ import annotations

import json
import hashlib
import importlib.metadata
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from reference_pipeline import pipeline as ref
from reference_pipeline import formation_retirements, utils

ROOT = Path(__file__).resolve().parents[1]
STEM = "results/formation_reference/oracle_1"
VERSION = "oracle1-formation-v2"
KEY = ["cusip", "date"]
FIRST = pd.Timestamp("2003-08-31")
LAST = pd.Timestamp("2020-09-30")
BURN = 36


def keys(frame):
    out = frame.copy()
    if out[KEY].isna().any().any():
        raise ValueError("missing bond or date key")
    out["date"] = pd.to_datetime(out["date"]) + pd.offsets.MonthEnd(0)
    out["cusip"] = out["cusip"].astype("string").str.strip().str.upper()
    if out.duplicated(KEY).any() or out["cusip"].eq("").any():
        raise ValueError("empty or repeated bond-month key")
    return out


def formation_panel(features, columns, coupon, issues, ice, first=FIRST, last=LAST):
    """Uses only formation features and eligibility records. Dates on output are holding months."""
    x = keys(features[KEY + columns])
    x["date"] += pd.offsets.MonthEnd(1)
    x = x.loc[x.date.between(first, last)].dropna(subset=columns)
    x = x.loc[x.oas.between(.005, .2) & x.spread_dur.ge(.25)].copy()
    rules = ref.ice_index_rules(x, coupon, issues, ice, ref.ICE_CHOICES)
    # Joining on the prior formation date keeps this screen independent of outcome coverage.
    retired = ice[["cusip", "fdate", "retired_at_formation"]].copy()
    if retired.retired_at_formation.isna().any() or not pd.api.types.is_bool_dtype(retired.retired_at_formation):
        raise ValueError("formation retirement flags must be present and boolean")
    retired["date"] = pd.to_datetime(retired.pop("fdate")) + pd.offsets.MonthEnd(1)
    x = x.loc[~np.logical_or.reduce(list(rules.values()))].merge(
        retired, on=KEY, how="left", validate="one_to_one")
    if x.retired_at_formation.isna().any():
        raise ValueError("formation universe is missing a retirement flag")
    x = x.loc[~x.pop("retired_at_formation")].sort_values(["date", "cusip"])
    x, *_ = ref.drop_thin_months(x, len(columns))
    x = x.reset_index(drop=True)
    if not np.isfinite(x[columns].to_numpy(float)).all():
        raise ValueError("non-finite formation characteristic")
    ranked = x.copy()
    ranked["scale_den"] = np.maximum(utils.dts_kpp_units(x.spread_dur.to_numpy(float),
                                                         x.oas.to_numpy(float)), ref.DTS_FLOOR)
    for col in columns:
        ranked[col] = x.groupby("date")[col].transform(utils.cross_sectional_rank_scale)
    return ranked, x


def attach_outcomes(formation, outcomes):
    """A missing whole return row or hedge leaves its formation row and ranks intact."""
    pay = keys(outcomes[KEY + ["ret_vw", "tret"]])
    result = formation.merge(pay, on=KEY, how="left", validate="one_to_one", sort=False)
    result["r_exc"] = result.pop("ret_vw").astype(float) - result.pop("tret").astype(float)
    result["r_dts"] = result.r_exc / result.scale_den
    if np.isinf(result.r_dts.to_numpy(float)).any():
        raise ValueError("infinite realised return")
    return result


def prepare():
    if os.environ.get("MINOBS_PACKAGE", "B").upper() != "B" or any(ref.CHAR_LAGS[c] != 1 for c in ref.CHARS):
        raise ValueError("the Stage 2 reference requires package B and one-month formation lags")
    data = ROOT / "data"
    features = keys(pd.read_parquet(ref.DATA_PATH, columns=KEY + ref.BASE_PANEL_CHARS))
    features = features.loc[features.date.between(FIRST - pd.offsets.MonthEnd(1), LAST - pd.offsets.MonthEnd(1))].copy()
    features = ref.attach_characteristic_files(features, ref.CHAR_FILES)
    features = ref.substitute_spread_to_d2d_floor(features)
    coupon = pd.read_parquet(data / "fisd_chars.parquet", columns=["cusip", "coupon_type"]).dropna()
    coupon["cusip"] = coupon.cusip.astype("string").str.strip().str.upper()
    issue_cols = ["complete_cusip", "offering_date", "maturity", "private_placement", "rule_144a"]
    issues = pd.read_parquet(data / "FISD_Mergent/fisd_mergedissue.parquet", columns=issue_cols)
    issues["cusip"] = issues.pop("complete_cusip").astype("string").str.strip().str.upper()
    ranked, raw = formation_panel(features, ref.CHARS, coupon.drop_duplicates("cusip"),
                                  issues.drop_duplicates("cusip"), formation_retirements.with_retirements(pd.read_parquet(ref.ICE_INPUTS)))
    # The outcome read happens after membership, rank transformations and scaling are fixed.
    total = keys(pd.read_parquet(ref.DATA_PATH, columns=KEY + ["ret_vw"]))
    hedge = keys(pd.read_parquet(ref.TRET_FORMATION, columns=KEY + ["tret_f"])).rename(columns={"tret_f": "tret"})
    return attach_outcomes(ranked, total.merge(hedge, on=KEY, validate="one_to_one", how="left")), raw


def target_weights(signals, gamma, history):
    """The interface exposes formation instruments, scale and previously fitted parameters only."""
    if not np.isfinite(signals.to_numpy(float)).all() or not np.isfinite(history).all():
        raise ValueError("unusable formation instruments or training factors")
    exposure = signals.to_numpy(float) @ gamma
    mu = history.mean(axis=1)
    expected = exposure @ mu
    low, high = utils.quintile_leg_masks(expected)
    spread = high.astype(float) / high.sum() - low.astype(float) / low.sum()
    cov = np.atleast_2d(np.cov(history, ddof=1))
    factor = utils.tangency_weights(mu, cov)
    tangency = np.linalg.lstsq(exposure.T, factor, rcond=None)[0]
    if not np.all(np.isfinite(tangency)) or not np.allclose(exposure.T @ tangency, factor, rtol=1e-8, atol=1e-10):
        raise ValueError("the formation cross-section cannot represent the tangency allocation")
    return expected, exposure, spread, tangency, factor


def fit(panel, emit):
    months = pd.DatetimeIndex(panel.date.unique()).sort_values()
    if not months.equals(pd.date_range(FIRST, LAST, freq=pd.offsets.MonthEnd())):
        raise ValueError("the reference requires every study month")
    instruments = [*ref.CHARS, "const"]
    position = pd.Categorical(panel.date, categories=months, ordered=True).codes
    obs = panel.r_dts.notna().to_numpy()
    z = panel[ref.CHARS].astype(float).assign(const=1.)
    idx = pd.MultiIndex.from_arrays([pd.factorize(panel.cusip, sort=True)[0], position])
    x = pd.DataFrame(z.to_numpy()[obs], index=idx[obs], columns=instruments)
    y = pd.Series(panel.r_dts.to_numpy()[obs], index=idx[obs])
    month_ids = position[obs]
    if len(np.unique(month_ids)) != len(months):
        raise ValueError("a training month has no observed payoff")
    gammas, histories, factors, fits, weights, factor_weights = [], [], [], [], [], []
    prev = None
    for t in range(BURN, len(months)):
        month = months[t]
        end = np.searchsorted(month_ids, t)
        prev = ref.fit_ipca_kpp(x.iloc[:end], y.iloc[:end], prev=prev, n_factors=5)
        history = np.asarray(prev.Factors, dtype=float)
        gamma = np.asarray(prev.Gamma, dtype=float)
        if history.shape != (5, t):
            raise ValueError("training history and holding month disagree")
        fc = [f"f{i+1}" for i in range(len(history))]
        here = position == t
        block = panel.loc[here].reset_index(drop=True)
        expected, exposure, spread, tangency, a = target_weights(z.loc[here], gamma, history)
        denominator = block.scale_den.to_numpy()
        base = block[["cusip"]].assign(month=month)
        for port, w in (("spread", spread), ("tangency", tangency)):
            weights.append(base.assign(portfolio=port, scaled_weight=w, dollar_position=w / denominator))
        factor_weights.append(pd.DataFrame({"month": month, "factor": range(1, len(a)+1), "weight": a}))
        # Ex-post cross-sectional factor fit is a measurement on priced bonds only.
        # Its bond mapping must never be used for the investible portfolio.
        priced = block.r_dts.notna().to_numpy()
        factor, _, rank, _ = np.linalg.lstsq(exposure[priced], block.loc[priced, "r_dts"], rcond=None)
        if rank < gamma.shape[1]:
            raise ValueError(f"insufficient priced exposures to identify ex-post factors in {month:%Y-%m}")
        fitted = exposure @ factor
        fits.append(block[KEY + ["r_exc", "scale_den"]].assign(actual=block.r_dts, expected=expected, fitted=fitted))
        gammas.append(pd.DataFrame(gamma, index=pd.Index(instruments, name="instrument"),
                                  columns=pd.RangeIndex(1, gamma.shape[1]+1, name="factor"))
                      .stack().rename("gamma").reset_index().assign(refit_month=str(month.to_period("M"))))
        histories.append(pd.DataFrame(history.T, columns=fc).assign(date=month, position=np.arange(t)))
        factors.append(dict(date=month, **dict(zip(fc, factor))))
        if t == BURN or (t-BURN+1) % 12 == 0:
            print(f"refit {t-BURN+1}/{len(months)-BURN}  {month:%Y-%m}", flush=True)
    estimates = ref.InstrumentedPCA(n_factors=5, intercept=False, max_iter=ref.KPP_ALS_MAX_ITER_IS,
                                    iter_tol=ref.KPP_ALS_TOL).fit(X=x, y=y)
    g_is, f_is = estimates.get_factors(label_ind=False)
    emit("gamma_in_sample.csv", pd.DataFrame(g_is, index=instruments, columns=fc), index=True)
    emit("factors_in_sample.csv", pd.DataFrame(np.asarray(f_is).T, index=months, columns=fc), index=True)
    prediction = pd.concat(fits, ignore_index=True)
    emit("oos_fit.parquet", prediction[KEY + ["actual", "fitted"]])
    emit("oos_predictions.parquet", prediction.rename(columns={"fitted":"predicted"}))
    emit("oos_gammas.parquet", pd.concat(gammas, ignore_index=True))
    emit("oos_train_factors.parquet", pd.concat(histories, ignore_index=True))
    emit("factors_oos.csv", pd.DataFrame(factors))
    w = pd.concat(weights, ignore_index=True)
    emit("portfolio_weights.parquet", w)
    emit("tangency_factor_weights.parquet", pd.concat(factor_weights, ignore_index=True))
    return prediction, w


def payoff(book, returns):
    """Account for every nonzero signed position. The observed contribution has no renormalisation."""
    held = book.loc[book.ne(0)]
    if not held.index.is_unique or not np.isfinite(held).all():
        raise ValueError("invalid target book")
    r = returns.reindex(held.index)
    known = r.notna()
    component = float(held[known] @ r[known]) if known.any() or held.empty else np.nan
    missing = int((~known).sum())
    return component, missing, float(held[~known].abs().sum()), component if not missing else np.nan


def account(prediction, weights):
    """Value the full formation book; measure target turnover even for incompletely valued months."""
    pred = prediction.set_index(["date", "cusip"]).sort_index()
    months = pred.index.get_level_values(0).unique()
    den = [pred.loc[m, "scale_den"] for m in months]
    rx = [pred.loc[m, "r_exc"] for m in months]
    month_rows = pd.DataFrame(index=months).rename_axis("month")
    grid = []
    for portfolio, prefix in (("spread", "ls"), ("tangency", "tangency")):
        portfolio_weights = weights.loc[weights.portfolio.eq(portfolio)].set_index(["month", "cusip"]).sort_index()
        if not portfolio_weights.index.equals(pred.index.set_names(["month","cusip"])):
            raise ValueError("portfolio weights must cover every formation row")
        raw = [portfolio_weights.loc[m, "scaled_weight"] for m in months]
        for tenth in range(10):
            gamma = tenth / 10
            scaled = utils.kpp_smooth_books(raw, [d.index for d in den], gamma, exit_rule="liquidate")
            dollars = [ref.dollar_positions(book, divisor) for book, divisor in zip(scaled, den)]
            components = pd.DataFrame([payoff(b, y) for b, y in zip(dollars, rx)],
                                      index=months, columns=["priced_contribution", "unpriced_count",
                                                             "unpriced_abs_dollars", "gross"])
            gross = components.gross.to_numpy()
            trades = {name: utils.kpp_forward_costs(books, gross)
                      for name, books in (("scaled_weights", scaled), ("dollar_positions", dollars))}
            if gamma == 0.0:
                for col in components:
                    month_rows[f"{prefix}_{col}"] = components[col]
                for name, trade in trades.items():
                    for label, arr in (("turnover_raw", trade["absdeltaw"]),
                                       ("cost", utils.TC_ONE_WAY * trade["absdeltaw"]),
                                       ("net_19bp", trade["net"])):
                        month_rows[f"{prefix}_{label}_{name}"] = np.r_[arr, np.nan]
            base = trades["scaled_weights"]
            grid.append(dict(portfolio=portfolio, gamma=gamma,
                             gross_sharpe=(utils.annualised_sharpe(gross, ddof=0)
                                           if np.isfinite(gross).all() else np.nan),
                             net_sharpe=(utils.annualised_net_sharpe(base["net"], gross[:-1])
                                         if np.isfinite(base["net"]).all() else np.nan),
                             turnover=float(np.mean(base["turnover"]))))
    return month_rows.reset_index(), pd.DataFrame(grid)


def describe(panel, prediction, monthly, smoothing):
    rows = []
    for portfolio, prefix in (("spread", "ls"), ("tangency", "tangency")):
        raw = smoothing[smoothing.portfolio.eq(portfolio) & smoothing.gamma.eq(0)].iloc[0]
        def number(x):
            return float(x) if np.isfinite(x) else None
        rows.append((portfolio, {
            "fully_priced_months": int(monthly[f"{prefix}_gross"].notna().sum()),
            "unpriced_positions": int(monthly[f"{prefix}_unpriced_count"].sum()),
            "gross_sharpe": number(raw.gross_sharpe), "net_sharpe_scaled_weights": number(raw.net_sharpe),
            "net_sharpe_dollar_positions": (number(utils.annualised_net_sharpe(
                monthly[f"{prefix}_net_19bp_dollar_positions"].iloc[:-1], monthly[f"{prefix}_gross"].iloc[:-1]))
                if monthly[f"{prefix}_net_19bp_dollar_positions"].iloc[:-1].notna().all() else None),
            "mean_target_cost_scaled_weights": float(monthly[f"{prefix}_cost_scaled_weights"].iloc[:-1].mean()),
            "mean_target_cost_dollar_positions": float(monthly[f"{prefix}_cost_dollar_positions"].iloc[:-1].mean())}))
    return {"reference_version": VERSION, "study_rows": len(panel), "observed_study_returns": int(panel.r_exc.notna().sum()),
            "oos_rows": len(prediction), "oos_missing_returns": int(prediction.r_exc.isna().sum()),
            "oos_months": len(monthly), "portfolios": dict(rows)}


def finish(folder):
    prefix = folder / "oracle_1"
    panel = pd.read_parquet(f"{prefix}_prepared_panel.parquet", columns=KEY + ["r_exc"])
    prediction = pd.read_parquet(f"{prefix}_oos_predictions.parquet")
    weights = pd.read_parquet(f"{prefix}_portfolio_weights.parquet")
    monthly, smoothing = account(prediction, weights)
    monthly.to_csv(f"{prefix}_monthly.csv", index=False, float_format="%.17g")
    smoothing.to_csv(f"{prefix}_smoothing.csv", index=False, float_format="%.17g")
    summary = describe(panel, prediction, monthly, smoothing)
    (folder / "oracle_1.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary


def source_hashes():
    files = [ref.DATA_PATH, ref.ICE_INPUTS, ref.TRET_FORMATION, ref.MANIFEST_PATH,
             ROOT / "data/FISD_Mergent/fisd_mergedissue.parquet", ROOT / "data/fisd_chars.parquet",
             formation_retirements.NOTICES, formation_retirements.SESSIONS,
             *(ROOT / "data" / name for name in ref.CHAR_FILES),
             *(ROOT / "reference_pipeline" / name for name in
               ("formation_reference.py", "formation_retirements.py", "pipeline.py", "utils.py", "minobs.py", "strategy_served.json"))]
    hashes = {}
    for path in sorted(set(files)):
        with path.open("rb") as handle:
            hashes[str(path.relative_to(ROOT))] = hashlib.file_digest(handle, "sha256").hexdigest()
    return hashes


def build():
    """Publish an immutable complete build. A failed or concurrent writer cannot replace a reference."""
    destination = (ROOT / STEM).parent
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f"Stage 2 reference already exists at {destination}; archive it before a new build")
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".formation-") as tmp:
        stage = Path(tmp) / "build"
        stage.mkdir()
        def emit(suffix, obj, index=False):
            target = stage / ("oracle_1_" + suffix)
            if suffix.endswith(".csv"):
                obj.to_csv(target, index=index)
            else:
                obj.to_parquet(target, index=index)
        before = source_hashes()
        panel, raw = prepare()
        emit("prepared_panel.parquet", panel)
        emit("prepared_unranked.parquet", raw)
        fit(panel, emit)
        result = finish(stage)
        if before != source_hashes():
            raise RuntimeError("a source changed during the reference build")
        package_versions = {name: importlib.metadata.version(name) for name in ("ipca","numpy","pandas","pyarrow")}
        provenance = {"reference_version": VERSION, "source_sha256": before, "packages": package_versions}
        (stage / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
        stage.rename(destination)
    print(json.dumps(result, indent=2), flush=True)
    return result


if __name__ == "__main__":
    build()
