"""Unsmoothed portfolio evidence, version 1.

Reference reconstruction uses saved estimation outputs, never fits IPCA. These
grader-side functions/files are not exposed to the model. A weight mismatch is
reference disagreement, not by itself evidence that an A instruction was broken.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from reference_pipeline.utils import quintile_leg_masks, tangency_weights

VERSION = "portfolio-weights-v1"
WEIGHT_FILE = "portfolio_weights.parquet"
FACTOR_FILE = "tangency_factor_weights.parquet"
WEIGHT_COLS = ["month", "cusip", "portfolio", "scaled_weight", "dollar_position"]
FACTOR_COLS = ["month", "factor", "weight"]
INPUT_FILES = ["oos_predictions.parquet", "prepared_panel.parquet", "gammas.parquet",
               "train_factors.parquet", "factors_oos.parquet"]
ATOL, RTOL = 1e-8, 1e-5  # existing element rule; no tolerance fitted to candidate results
TC = 0.00189
TARGET_VOL = 0.01


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dates(d: pd.DataFrame, col: str = "date") -> pd.DataFrame:
    d = d.copy()
    d[col] = pd.to_datetime(d[col].astype(str)) + pd.offsets.MonthEnd(0)
    return d


def unique(d: pd.DataFrame, keys: list[str], name: str) -> None:
    if d[keys].isna().any().any() or d.duplicated(keys).any():
        raise ValueError(f"{name}: null or duplicate keys")


def finite(d: pd.DataFrame, cols: list[str], name: str) -> None:
    if not np.isfinite(d[cols].to_numpy(dtype=float)).all():
        raise ValueError(f"{name}: non-finite values")


def load_inputs(folder: Path) -> dict:
    return {f: pd.read_parquet(folder / f) for f in INPUT_FILES}


def reconstruct(inputs: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reference default: percentile spread, no-ridge tangency, held-month weights.

    Dense bond rows include zero holdings. Net overlapping spread legs are summed.
    Tangency is absent in months where its reference solution is unavailable.
    """
    o = dates(inputs["oos_predictions.parquet"])
    p = dates(inputs["prepared_panel.parquet"])
    g = dates(inputs["gammas.parquet"], "refit_month")
    tr = dates(inputs["train_factors.parquet"])
    for d, keys, name in [(o, ["date", "cusip"], "predictions"),
                           (p, ["date", "cusip"], "panel"),
                           (g, ["refit_month", "instrument", "factor"], "gammas"),
                           (tr, ["date", "position"], "training factors")]:
        unique(d, keys, name)
    finite(o, ["actual", "expected", "scale_den", "r_exc"], "predictions")
    if (o.scale_den <= 0).any():
        raise ValueError("non-positive scale denominator")
    pg = dict(tuple(p.groupby("date")))
    gg = dict(tuple(g.groupby("refit_month")))
    tg = dict(tuple(tr.groupby("date")))
    books, factors = [], []
    for month, x in o.groupby("date", sort=True):
        x = x.sort_values("cusip").reset_index(drop=True)
        base = pd.DataFrame({"month": month, "cusip": x.cusip})
        low, high = quintile_leg_masks(x.expected.to_numpy(), 5)
        w = high.astype(float) / max(int(high.sum()), 1) - low.astype(float) / max(int(low.sum()), 1)
        books.append(base.assign(portfolio="spread", scaled_weight=w, dollar_position=w / x.scale_den))
        gm = gg[month].pivot(index="instrument", columns="factor", values="gamma").sort_index(axis=1)
        ids = list(gm.columns)
        if ids != list(range(1, len(ids) + 1)):
            raise ValueError("non-contiguous factor identifiers")
        hist = tg[month].sort_values("position")[[f"f{i}" for i in ids]].to_numpy(float)
        if len(hist) < 2:
            continue
        finite(gm, list(gm.columns), "gammas")
        if not np.isfinite(hist).all():
            raise ValueError("non-finite training factors")
        cov = np.atleast_2d(np.cov(hist.T) if len(ids) > 1 else np.var(hist))
        a = tangency_weights(hist.mean(axis=0), cov, ridge=0.0)
        if not np.isfinite(a).all():
            continue
        panel = pg[month].set_index("cusip").reindex(x.cusip).assign(const=1.0)
        z = panel[list(gm.index)].to_numpy(float)
        if not np.isfinite(z).all():
            raise ValueError("missing/non-finite instruments for predicted bonds")
        b = z @ gm.to_numpy(float)
        try:
            fw = np.linalg.solve(b.T @ b, b.T)
        except np.linalg.LinAlgError:
            fw = np.linalg.pinv(b.T @ b) @ b.T
        w = fw.T @ a
        books.append(base.assign(portfolio="tangency", scaled_weight=w, dollar_position=w / x.scale_den))
        factors.append(pd.DataFrame({"month": month, "factor": ids, "weight": a}))
    return (pd.concat(books, ignore_index=True)[WEIGHT_COLS],
            pd.concat(factors, ignore_index=True)[FACTOR_COLS] if factors else pd.DataFrame(columns=FACTOR_COLS))


def accounting(weights: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    """Independent sum-product reconciliation, including exits on the union of IDs.

    Cost timing is the existing reference convention: trade t -> t+1 charged to
    t; no initial build charge and no final net return. Both cost bases reported.
    """
    w = dates(weights, "month")
    o = dates(predictions).rename(columns={"date": "month"})
    unique(w, ["month", "cusip", "portfolio"], "weights")
    unique(o, ["month", "cusip"], "predictions")
    finite(w, ["scaled_weight", "dollar_position"], "weights")
    finite(o, ["actual", "r_exc", "scale_den"], "predictions")
    if (o.scale_den <= 0).any():
        raise ValueError("non-positive scale denominator")
    if not set(w.portfolio) <= {"spread", "tangency"}:
        raise ValueError("unknown portfolio")
    m = w.merge(o[["month", "cusip", "actual", "r_exc", "scale_den"]],
                on=["month", "cusip"], how="left", validate="many_to_one")
    finite(m, ["actual", "r_exc", "scale_den"], "weight return alignment")
    out = []
    for portfolio, d in m.groupby("portfolio"):
        months = list(d.groupby("month", sort=True))
        for i, (month, x) in enumerate(months):
            # Dense export: a zero holding must be explicit, not inferred from an omitted bond.
            expected = set(o.loc[o.month == month, "cusip"])
            if set(x.cusip) != expected:
                raise ValueError("weights must include every input bond in each reported portfolio-month")
            a = x.set_index("cusip")
            row = {"month": month, "portfolio": portfolio,
                   "gross": float(a.scaled_weight @ a.actual),
                   "gross_dollar": float(a.dollar_position @ a.r_exc),
                   "conversion_max_error": float(np.max(np.abs(a.dollar_position - a.scaled_weight / a.scale_den))),
                   "turnover": np.nan, "net": np.nan, "turnover_dollar": np.nan, "net_dollar": np.nan}
            if i + 1 < len(months):
                b = months[i + 1][1].set_index("cusip")
                keys = a.index.union(b.index)
                for col, suffix in [("scaled_weight", ""), ("dollar_position", "_dollar")]:
                    change = float((b[col].reindex(keys, fill_value=0) - a[col].reindex(keys, fill_value=0)).abs().sum())
                    row["turnover" + suffix] = change
                    row["net" + suffix] = row["gross" + suffix] - TC * change
            out.append(row)
    return pd.DataFrame(out)


def series_checks(reconstructed: pd.DataFrame, monthly: pd.DataFrame) -> dict:
    m = dates(monthly, "month")
    unique(m, ["month"], "monthly")
    checks = {}
    for port, fields in {"spread": {"gross": "ls_gross", "net": "ls_net_19bp_scaled_weights",
                                      "turnover": "ls_turnover_raw_scaled_weights"},
                         "tangency": {"gross": "tangency_gross", "net": "tangency_net_19bp_scaled_weights"}}.items():
        a = reconstructed[reconstructed.portfolio == port].set_index("month")
        for field, column in fields.items():
            ref = m.set_index("month")[column]
            got = a[field].reindex(ref.index).to_numpy(float)
            want = ref.to_numpy(float)
            ok = np.isclose(got, want, atol=ATOL, rtol=RTOL, equal_nan=True)
            err = np.abs(got - want)
            checks[column] = {"passed": bool(ok.all()), "mismatched_months": int((~ok).sum()),
                              "max_abs_error": float(np.nanmax(err)) if np.isfinite(err).any() else None}
        extra = a.index.difference(m.month)
        if len(extra):
            checks[port + "_extra_months"] = {"passed": False, "count": len(extra)}
    return checks


def build_reference(folder: Path, output: Path) -> dict:
    inputs = load_inputs(folder / "inputs")
    w, f = reconstruct(inputs)
    acc = accounting(w, inputs["oos_predictions.parquet"])
    checks = series_checks(acc, pd.read_csv(folder / "targets/monthly.csv"))
    if not all(x["passed"] for x in checks.values()):
        raise ValueError("reference weights do not reconcile: " + json.dumps(checks))
    diagnostics = grade_weights(w, f, w, pd.read_csv(folder / "targets/monthly.csv"), inputs)
    if diagnostics["outcome"] != "equivalent":
        raise ValueError("reference weight validation failed: " + json.dumps(diagnostics))
    output.mkdir(parents=True, exist_ok=True)
    w.to_parquet(output / WEIGHT_FILE, index=False)
    f.to_parquet(output / FACTOR_FILE, index=False)
    sources = {"inputs/" + name: sha(folder / "inputs" / name) for name in INPUT_FILES}
    sources["targets/monthly.csv"] = sha(folder / "targets/monthly.csv")
    report = {"version": VERSION, "sources": sources, "targets": {name: sha(output / name) for name in [WEIGHT_FILE, FACTOR_FILE]},
              "weight_rows": len(w), "factor_rows": len(f), "checks": checks, "diagnostics": diagnostics,
              "module_sha256": sha(Path(__file__)), "reference_utils_sha256": sha(Path(__file__).resolve().parents[2] / "reference_pipeline/utils.py")}
    (output / "weights_provenance.json").write_text(json.dumps(report, indent=2))
    return report


def validate_reference(folder: Path) -> None:
    """Fail closed on stale/missing evidence; callers classify this as benchmark fault."""
    target = folder / "targets"
    report = json.loads((target / "weights_provenance.json").read_text())
    if report.get("version") != VERSION:
        raise ValueError("weight reference version is stale")
    expected_sources = {"inputs/" + f for f in INPUT_FILES} | {"targets/monthly.csv"}
    if set(report.get("sources", {})) != expected_sources or set(report.get("targets", {})) != {WEIGHT_FILE, FACTOR_FILE}:
        raise ValueError("weight reference provenance is incomplete")
    for name, digest in report["sources"].items():
        if sha(folder / name) != digest:
            raise ValueError("weight reference source changed: " + name)
    for name, digest in report["targets"].items():
        if sha(target / name) != digest:
            raise ValueError("weight reference target changed: " + name)
    if report.get("module_sha256") != sha(Path(__file__)) or report.get("reference_utils_sha256") != sha(Path(__file__).resolve().parents[2] / "reference_pipeline/utils.py"):
        raise ValueError("weight reconstruction/check code changed; rebuild reference evidence")


def compare_weights(ours: pd.DataFrame, reference: pd.DataFrame) -> dict:
    g, r = dates(ours, "month"), dates(reference, "month")
    key = ["month", "cusip", "portfolio"]
    unique(g, key, "candidate weights")
    finite(g, ["scaled_weight", "dollar_position"], "candidate weights")
    unique(r, key, "reference weights")
    finite(r, ["scaled_weight", "dollar_position"], "reference weights")
    m = r.merge(g, on=key, how="outer", suffixes=("_r", "_g"), indicator=True, validate="one_to_one")
    missing, extra = int((m._merge == "left_only").sum()), int((m._merge == "right_only").sum())
    by_portfolio = {}
    passed = not (missing or extra)
    for port, d in m.groupby("portfolio"):
        measures = {}
        for col in ["scaled_weight", "dollar_position"]:
            a, b = d[col + "_r"].to_numpy(float), d[col + "_g"].to_numpy(float)
            ok = np.isclose(b, a, rtol=RTOL, atol=ATOL, equal_nan=False)
            active = (np.abs(a) > ATOL) | (np.abs(b) > ATOL)
            paired = np.isfinite(a) & np.isfinite(b)
            measures[col] = {"share_matching": float(ok.mean()), "mismatched_rows": int((~ok).sum()),
                             "active_share_matching": float(ok[active].mean()) if active.any() else None,
                             "max_abs_error": float(np.abs(a[paired] - b[paired]).max()) if paired.any() else None}
            passed = passed and bool(ok.all())
        by_portfolio[str(port)] = measures
    return {"passed": bool(passed), "missing_rows": missing, "extra_rows": extra, "by_portfolio": by_portfolio}


def factor_checks(weights: pd.DataFrame, factor_weights: pd.DataFrame, inputs: dict) -> dict:
    """Check declared tangency factors against own training data and bond exposures.

    L5 uses generated L3 inputs, so factor rotations are not compared naively
    against Oracle 1. The bond mapping is a reference-convention diagnostic;
    failing it alone does not establish violation of an unspecified A rule.
    """
    w, f = dates(weights, "month"), dates(factor_weights, "month")
    unique(f, ["month", "factor"], "factor allocations")
    finite(f, ["weight", "factor"], "factor allocations")
    tan = w[w.portfolio == "tangency"]
    if set(f.month) != set(tan.month):
        raise ValueError("factor allocation months differ from tangency weight months")
    panel = dates(inputs["prepared_panel.parquet"])
    gammas = dates(inputs["gammas.parquet"], "refit_month")
    train = dates(inputs["train_factors.parquet"])
    realised = dates(inputs["factors_oos.parquet"])
    for d, keys, name in [(panel, ["date", "cusip"], "panel"),
                           (gammas, ["refit_month", "instrument", "factor"], "gammas"),
                           (train, ["date", "position"], "train factors"),
                           (realised, ["date"], "realised factors")]:
        unique(d, keys, name)
    pg, gg, tg = dict(tuple(panel.groupby("date"))), dict(tuple(gammas.groupby("refit_month"))), dict(tuple(train.groupby("date")))
    rg, wg = realised.set_index("date"), dict(tuple(tan.groupby("month")))
    pred = dates(inputs["oos_predictions.parquet"]).set_index(["date", "cusip"])
    risks, mapping_bad, gross_bad = [], 0, 0
    for month, a in f.groupby("month", sort=True):
        gm = gg[month].pivot(index="instrument", columns="factor", values="gamma").sort_index(axis=1)
        ids = list(gm.columns)
        if set(a.factor) != set(ids) or ids != list(range(1, len(ids) + 1)):
            raise ValueError("factor allocation identifiers differ from input factor basis")
        coeff = a.set_index("factor").loc[ids, "weight"].to_numpy(float)
        hist = tg[month].sort_values("position")[[f"f{i}" for i in ids]].to_numpy(float)
        if len(hist) < 2 or not np.isfinite(hist).all():
            raise ValueError("invalid training history for tangency risk check")
        cov = np.atleast_2d(np.cov(hist.T) if len(ids) > 1 else np.var(hist))
        variance = float(coeff @ cov @ coeff)
        risk = np.sqrt(variance) if variance >= 0 else np.nan
        risks.append(float(risk))
        book = wg[month].set_index("cusip").sort_index()
        z = pg[month].set_index("cusip").reindex(book.index).assign(const=1.0)[list(gm.index)].to_numpy(float)
        b = z @ gm.to_numpy(float)
        if not np.isfinite(b).all():
            raise ValueError("non-finite factor loadings")
        try:
            mapped = np.linalg.solve(b.T @ b, b.T).T @ coeff
        except np.linalg.LinAlgError:
            mapped = (np.linalg.pinv(b.T @ b) @ b.T).T @ coeff
        mapping_bad += int((~np.isclose(mapped, book.scaled_weight, atol=ATOL, rtol=RTOL)).sum())
        actual = pred.loc[month].reindex(book.index).actual.to_numpy(float)
        gross = float(book.scaled_weight.to_numpy(float) @ actual)
        fgross = float(coeff @ rg.loc[month, [f"f{i}" for i in ids]].to_numpy(float))
        gross_bad += int(not np.isclose(gross, fgross, atol=ATOL, rtol=RTOL))
    ok = np.isclose(risks, TARGET_VOL, atol=ATOL, rtol=RTOL)
    return {"risk_target_passed": bool(ok.all()), "risk_mismatched_months": int((~ok).sum()),
            "risk_max_abs_error": float(np.max(np.abs(np.array(risks) - TARGET_VOL))) if risks else None,
            "bond_mapping_passed": mapping_bad == 0, "bond_mapping_mismatched_rows": mapping_bad,
            "factor_gross_passed": gross_bad == 0, "factor_gross_mismatched_months": gross_bad,
            "months_checked": len(risks)}


def grade_weights(weights: pd.DataFrame, factor_weights: pd.DataFrame, reference: pd.DataFrame,
                  monthly: pd.DataFrame, inputs: dict) -> dict:
    """Separate reference-agreement and reconciliation evidence, no causal labels."""
    try:
        if not set(WEIGHT_COLS) <= set(weights) or not set(FACTOR_COLS) <= set(factor_weights):
            raise ValueError("weight outputs lack required columns")
        agreement = compare_weights(weights, reference)
        acc = accounting(weights, inputs["oos_predictions.parquet"])
        checks = series_checks(acc, monthly)
        # Conversion checked elementwise, with relative tolerance (not a max-error-only test).
        joined = dates(weights, "month").merge(dates(inputs["oos_predictions.parquet"]).rename(columns={"date": "month"})[
            ["month", "cusip", "scale_den"]], on=["month", "cusip"], validate="many_to_one")
        conversion = np.isclose(joined.dollar_position, joined.scaled_weight / joined.scale_den, atol=ATOL, rtol=RTOL)
        checks["dollar_conversion"] = {"passed": bool(conversion.all()), "mismatched_rows": int((~conversion).sum())}
        gross_units = np.isclose(acc.gross, acc.gross_dollar, atol=ATOL, rtol=RTOL)
        checks["gross_return_units"] = {"passed": bool(gross_units.all()), "mismatched_months": int((~gross_units).sum())}
        fc = factor_checks(weights, factor_weights, inputs)
        consistent = all(x["passed"] for x in checks.values())
        factors_ok = all(fc[k] for k in ["risk_target_passed", "bond_mapping_passed", "factor_gross_passed"])
        return {"version": VERSION, "outcome": "equivalent" if agreement["passed"] and consistent and factors_ok else "reference_mismatch",
                "reference_agreement": agreement, "accounting_passed": consistent, "accounting": checks,
                "factor_checks": fc, "structural": [],
                "interpretation": "Tested reference conventions; not an automatic instruction-compliance classification."}
    except (ValueError, KeyError, TypeError, np.linalg.LinAlgError) as exc:
        # Do not echo identifiers/data values into feedback. Full traceback may be collected offline.
        return {"version": VERSION, "outcome": "invalid_output", "structural": ["invalid weight tables or incompatible upstream inputs"],
                "error_type": type(exc).__name__}
