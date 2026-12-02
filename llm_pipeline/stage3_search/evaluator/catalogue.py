"""The frozen search space: 192 model paths, 103,680 spread and 21,600 tangency configurations (page 3), in one fixed
order that does not depend on any outcome. The vocabulary is read from the single source of the request component,
llm_pipeline/stage3_search/v46/domain.py (SETTINGS), and every entry is passed through its read_proposal, so the catalogue,
the prompt and the evaluator share one canonical form (page 9)."""
from __future__ import annotations

import importlib.util
import itertools
import json

from . import config as C

MODEL_SETTINGS = ("factors", "return_scaling", "characteristics", "fit_history", "pricing_alpha")


def domain():
    """v46/domain.py, loaded by path under a private module name (the request component is not a package)."""
    spec = importlib.util.spec_from_file_location("_stage3_v46_domain", C.V46 / "domain.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_DOMAIN = None


def _d():
    global _DOMAIN
    if _DOMAIN is None:
        _DOMAIN = domain()
    return _DOMAIN


def canonical(strategy: str, config: dict) -> dict:
    """The canonical configuration, or ValueError. The runner owns INVALID_CONFIGURATION; the evaluator only accepts
    configurations that are already canonical."""
    out, err = _d().read_proposal(strategy, config)
    if err is not None:
        raise ValueError(f"not a valid {strategy} configuration: {config!r}")
    return out


def key(strategy: str, config: dict) -> str:
    """Cache key on integer and category identifiers (page 8): settings in the order of the request component, smoothing in
    tenths."""
    c = canonical(strategy, config)
    parts = []
    for name in _d().settings_of(strategy):
        v = c[name]
        parts.append(f"{name}={int(round(v * 10))}" if name == "smoothing" else f"{name}={v}")
    return strategy + "|" + "|".join(parts)


def enumerate_configs(strategy: str):
    """Every canonical configuration of the strategy, in fixed catalogue order (the product of the settings in the order and
    value order of domain.SETTINGS; at one factor the covariance estimator is 'sample' only)."""
    d = _d()
    names = d.settings_of(strategy)
    values = [list(d.SETTINGS[n][1]) for n in names]
    seen = set()
    for combo in itertools.product(*values):
        cfg = dict(zip(names, combo))
        if strategy == "tangency" and cfg["factors"] == 1 and cfg["covariance_estimator"] != "sample":
            continue
        c = canonical(strategy, cfg)
        k = key(strategy, c)
        if k in seen:
            raise AssertionError(f"duplicate catalogue entry {k}")
        seen.add(k)
        yield c


def model_paths():
    d = _d()
    return [dict(zip(MODEL_SETTINGS, combo)) for combo in itertools.product(*[list(d.SETTINGS[n][1]) for n in MODEL_SETTINGS])]


def counts() -> dict:
    return {"model_paths": len(model_paths()), "spread": sum(1 for _ in enumerate_configs("spread")),
            "tangency": sum(1 for _ in enumerate_configs("tangency"))}


def write(directory) -> dict:
    """Write catalogue_<strategy>.jsonl (index, key, configuration) and catalogue_counts.json. No backtest is run."""
    from pathlib import Path
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    out = {"model_paths": len(model_paths()), "domain_sha256": C.sha256_file(C.V46 / "domain.py")}
    for strategy in ("spread", "tangency"):
        n = 0
        with open(directory / f"catalogue_{strategy}.jsonl", "w") as f:
            for i, c in enumerate(enumerate_configs(strategy)):
                f.write(json.dumps({"index": i, "key": key(strategy, c), "config": c}) + "\n"); n += 1
        out[strategy] = n
        out[f"{strategy}_sha256"] = C.sha256_file(directory / f"catalogue_{strategy}.jsonl")
    out["total"] = out["spread"] + out["tangency"]
    (directory / "catalogue_counts.json").write_text(json.dumps(out, indent=1))
    return out
