"""Stage 2 reference identity and observable portfolio outputs for Oracle 1."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from llm_pipeline.stage2_codegen import grader_levels as gl
# Columns of the formation-first contract (version 2); defined here since the stage-two contract in levels.py describes
# the historical reference.
FORMATION_MONTHLY = [f"{p}_{s}" for p in ("ls", "tangency") for s in
                     ("priced_contribution", "unpriced_count", "unpriced_abs_dollars", "gross",
                      "turnover_raw_scaled_weights", "cost_scaled_weights", "net_19bp_scaled_weights",
                      "turnover_raw_dollar_positions", "cost_dollar_positions", "net_19bp_dollar_positions")]
FORMATION_OUTPUTS = ["portfolio_weights.parquet", "tangency_factor_weights.parquet"]

VERSION = "oracle1-formation-v2"
SCHEMA = {"monthly.csv": (["month"], FORMATION_MONTHLY),
          "smoothing.csv": (["portfolio", "gamma"], ["gross_sharpe", "net_sharpe", "turnover"]),
          FORMATION_OUTPUTS[0]: (["month", "cusip", "portfolio"], ["scaled_weight", "dollar_position"]),
          FORMATION_OUTPUTS[1]: (["month", "factor"], ["weight"])}


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def sealed_files(root):
    return sorted([root / "schema.json", *(p for p in root.glob("L[234]/*/*")
                                            if p.parent.name in {"inputs","targets"} and p.is_file())])


def write_seal(path, summary):
    files = sealed_files(path.parent)
    expected = {path.parent/"L4/targets"/name for name in SCHEMA}
    if not expected <= set(files):
        raise ValueError("incomplete portfolio targets")
    record = dict(summary, files={str(p.relative_to(path.parent)): digest(p) for p in files})
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


def check_seal(root):
    seal = root / "formation_reference.json"
    if not seal.is_file():
        raise ValueError("Formation-first reference has not been built. Stage 2 is on hold.")
    record = json.loads(seal.read_text())
    if record.get("reference_version") != VERSION:
        raise ValueError("unexpected Stage 2 reference version")
    actual = {str(p.relative_to(root)): digest(p) for p in sealed_files(root)}
    if record.get("files") != actual:
        raise ValueError("Stage 2 inputs, targets or schema differ from the sealed formation reference")
    return record


def score(ours, reference):
    """Check the entire formation book and observed amounts. Missing full payoffs have a separate status."""
    failed, shares = [], {}
    for name, (keys, columns) in SCHEMA.items():
        r, g = reference[name].copy(), ours[name].copy()
        if not set(keys + columns).issubset(r) or r.empty:
            raise ValueError("invalid reference: " + name)
        if not set(keys + columns).issubset(g):
            failed.append(f"{name}: required columns missing")
            continue
        if "month" in keys:
            for table in (r, g):
                table["month"] = pd.to_datetime(table["month"], errors="raise")
        structural = gl.key_structure(g, r, keys, name)
        if structural:
            failed.extend(structural)
            continue
        joined = r.merge(g, on=keys, validate="one_to_one", suffixes=("_r","_g"))
        for col in columns:
            a = pd.to_numeric(joined[col + "_r"], errors="raise").to_numpy(float)
            b = pd.to_numeric(joined[col + "_g"], errors="raise").to_numpy(float)
            if np.isinf(a).any():
                raise ValueError("invalid reference value: " + name + " " + col)
            if name == "smoothing.csv":
                tol = gl.TURNOVER_TOL if col == "turnover" else gl.SHARPE_TOL
                ok = np.isclose(b, a, atol=tol, rtol=0, equal_nan=True)
            elif col.endswith("_count"):
                ok = b == a
            else:
                ok = np.isclose(b, a, atol=gl.ATOL, rtol=gl.RTOL, equal_nan=True)
            shares[name + "/" + col] = float(ok.mean())
            if not ok.all():
                failed.append(f"{name} {col}: {int((~ok).sum()):,} values differ")
    monthly = reference["monthly.csv"]
    coverage = {p: int(monthly[f"{col}_gross"].notna().sum()) for p,col in (("spread","ls"),("tangency","tangency"))}
    return {"outcome": "ran_but_wrong" if failed else "equivalent", "failed": failed,
            "reference_version": VERSION, "equivalence_scope": "formation holdings, observable payoffs, costs and missingness",
            "fully_priced_months": coverage, "full_performance_verifiable": all(v == len(monthly) for v in coverage.values()),
            "share_by_series": shares, "share_within_tolerance": 0. if failed else 1.}


def read_outputs(folder):
    return {name: (pd.read_csv(folder/name) if name.endswith(".csv") else pd.read_parquet(folder/name))
            for name in SCHEMA}
