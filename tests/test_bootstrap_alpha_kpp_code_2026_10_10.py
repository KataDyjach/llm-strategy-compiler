"""The alpha test as KPP's Table_3.m runs it, saved draws, --max-rating."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reference_pipeline"))
import kpp_bootstrap as kb  # noqa: E402


def _data():
    rng = np.random.default_rng(3)
    T, N, L, K = 40, 100, 4, 2
    periods = np.repeat(np.arange(T), N)
    Z = np.column_stack([rng.normal(size=(T * N, L - 1)), np.ones(T * N)])
    G = rng.normal(size=(L, K))
    F = rng.normal(size=(T, K)) * 0.05 + 0.02
    r = np.einsum("nk,nk->n", Z @ G, F[periods]) + rng.normal(scale=0.05, size=T * N)
    return Z, r, periods, K, [f"c{i}" for i in range(L)]


def test_blocks_follow_table_3_lines_300_308():
    rng = np.random.default_rng(0)
    idx = kb._blocks(rng, 20, 7)
    assert len(idx) == 20 and idx.min() >= 0 and idx.max() <= 19
    # consecutive runs of at most 7, each ending at a block's end or at the last month
    runs, cur = [], 1
    for a, b in zip(idx[:-1], idx[1:]):
        if b == a + 1:
            cur += 1
        else:
            runs.append(cur)
            cur = 1
    assert max(runs + [cur]) <= 14   # two blocks can meet by chance; one block alone is at most 7


def test_kpp_code_alpha_runs_and_kps_default_unchanged():
    Z, r, periods, K, names = _data()
    d1, d2 = {}, {}
    p0, w0, rows0 = kb.bootstrap_both(Z, r, periods, K, names, n_sim=8, verbose=False)
    p1, w1, rows1 = kb.bootstrap_both(Z, r, periods, K, names, n_sim=8, verbose=False, draws_out=d1)
    assert (p0, w0, rows0) == (p1, w1, rows1)              # saving draws changes nothing
    assert set(d1) == {"alpha", *names} and all(len(v[1]) == 8 for v in d1.values())
    p2, w2, rows2 = kb.bootstrap_both(Z, r, periods, K, names, n_sim=8, verbose=False,
                                      alpha_mode="kpp_code", with_gamma=False, draws_out=d2)
    assert rows2 == [] and 0.0 <= p2 <= 100.0 and set(d2) == {"alpha"}


def test_pipeline_has_the_three_switches():
    src = (ROOT / "reference_pipeline/pipeline.py").read_text(encoding="utf-8")
    for s in ('"--boot-alpha-mode"', '"--boot-alpha-only"', '"--max-rating"', '_bootstrap_draws.npz',
              'df = df[df["rating"] <= max_rating]', 'f"_rtg{max_rating}"'):
        assert s in src, s
    assert "MOM_WIN, MOM_MIN = 6, 6" in (ROOT / "reference_pipeline/build_kp2022_chars.py").read_text()
