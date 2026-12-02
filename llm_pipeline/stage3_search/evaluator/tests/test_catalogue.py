"""The frozen search space (protocol page 3)."""
import json

from llm_pipeline.stage3_search.evaluator import catalogue, model


def test_counts_and_structure(tmp_path):
    assert catalogue.counts() == {"model_paths": 192, "spread": 103680, "tangency": 21600}
    paths = {model.ModelPath.of(p).key for p in catalogue.model_paths()}
    assert paths == {p.key for p in model.all_paths()} and len(paths) == 192
    per_path = {}
    for c in catalogue.enumerate_configs("tangency"):
        k = model.ModelPath.of(c).key; per_path[k] = per_path.get(k, 0) + 1
    assert sorted(set(per_path.values())) == [60, 120]
    assert sum(1 for k, v in per_path.items() if v == 60) == 24 and all(k.startswith("k1__") for k, v in per_path.items() if v == 60)
    assert sum(1 for v in per_path.values() if v == 120) == 168
    per_path = {}
    for c in catalogue.enumerate_configs("spread"):
        k = model.ModelPath.of(c).key; per_path[k] = per_path.get(k, 0) + 1
    assert set(per_path.values()) == {540} and len(per_path) == 192
    out = catalogue.write(tmp_path)
    assert out["total"] == 125280
    first = json.loads((tmp_path / "catalogue_tangency.jsonl").read_text().splitlines()[0])
    assert first["index"] == 0 and first["config"]["factors"] == 1 and first["config"]["covariance_estimator"] == "sample"
    again = catalogue.write(tmp_path / "again")                              # a fixed order, independent of any outcome
    assert again["spread_sha256"] == out["spread_sha256"] and again["tangency_sha256"] == out["tangency_sha256"]


def test_key_uses_integer_and_category_identifiers():
    c = next(catalogue.enumerate_configs("spread"))
    k = catalogue.key("spread", dict(c, smoothing=0.7))
    assert "smoothing=7" in k and "retention_buffer=0" in k and k.startswith("spread|factors=1|")
    assert catalogue.key("spread", dict(c, smoothing=0.7)) != catalogue.key("spread", dict(c, smoothing=0.6))
