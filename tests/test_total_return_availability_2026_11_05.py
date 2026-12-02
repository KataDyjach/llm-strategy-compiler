"""Monthly characteristics on total returns when the Treasury hedge is missing."""
import numpy as np
import pandas as pd

from reference_pipeline import build_monthly_chars as builder


def test_missing_treasury_affects_only_excess_return_statistic(tmp_path, monkeypatch):
    months = pd.date_range("2015-01-01", periods=24, freq="MS")
    returns = np.linspace(-0.03, 0.09, len(months)) ** 2
    frame = pd.DataFrame({"cusip": "TESTBOND", "date": months, "ret_vw": returns, "tret": 0.001})
    frame.loc[[19, 22], "tret"] = np.nan
    frame.to_parquet(tmp_path / "main_panel_2025.parquet")
    out = tmp_path / "result.parquet"
    monkeypatch.setattr(builder, "DATA", tmp_path)
    monkeypatch.setattr(builder, "OUT", out)
    builder.main()
    built = pd.read_parquet(out).set_index("date")
    for i in [22, 23]:
        row = built.loc[months[i]]
        history = returns[:i + 1]
        centred = history - history.mean()
        np.testing.assert_allclose(row.mom6_m, returns[i-5:i].sum(), rtol=1e-6)
        np.testing.assert_allclose(row.bond_vol_m, history.std(ddof=1), rtol=1e-6)
        np.testing.assert_allclose(row.bond_skew_m, (centred**3).mean()/history.std()**3, rtol=1e-5)
    assert np.isnan(built.loc[months[22], "var_m"])
    excess = (frame.ret_vw - frame.tret).dropna()
    np.testing.assert_allclose(built.loc[months[23], "var_m"], excess.nsmallest(2).iloc[-1], rtol=1e-6)
