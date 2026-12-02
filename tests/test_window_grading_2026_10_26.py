"""L1 grades exactly the bond-months whose values feed the sample window's return months (one month
earlier at both ends), and the level files cover the same return months."""
import sys
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from llm_pipeline.stage2_codegen import grader_l1  # noqa: E402

SAMPLE = ("2003-08-31", "2020-09-30")     # data_specification, Sample window (pipeline.py WINDOWS['kp2022'])


def test_l1_window_is_the_sample_window_moved_back_one_month():
    first, last = (pd.Timestamp(s) - pd.offsets.MonthEnd(1) for s in SAMPLE)
    assert (grader_l1.WINDOW_FIRST, grader_l1.WINDOW_LAST) == (first, last)
    k = grader_l1.panel_keys()
    assert k["date"].min() >= first and k["date"].max() <= last and len(k) == 1_261_235


def test_level_answer_file_covers_the_sample_window():
    p = ROOT / "data/stage2_levels/oracle_1/L2/targets/prepared_panel.parquet"
    d = pd.to_datetime(pd.read_parquet(p, columns=["date"])["date"]) + pd.offsets.MonthEnd(0)
    assert (d.min(), d.max()) == tuple(pd.Timestamp(s) for s in SAMPLE)
