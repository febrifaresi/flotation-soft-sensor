"""Data tests for bronze, silver and gold. Run after `python run_all.py bronze silver gold`."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import BRONZE, GOLD, HORIZONS, LAB_DELAY_HOURS, PROCESS, SILVER  # noqa: E402


@pytest.fixture(scope="module")
def hourly():
    return pd.read_parquet(SILVER / "hourly.parquet")


@pytest.fixture(scope="module")
def gold():
    return pd.read_parquet(GOLD / "features.parquet")


def test_bronze_complete_and_hashed():
    raw = pd.read_parquet(BRONZE / "flotation_raw.parquet", columns=["_row"])
    assert len(raw) == 737_453
    man = json.loads((BRONZE / "_manifest.json").read_text())
    assert "fa1fb0c9" in json.dumps(man)


def test_hourly_grid_is_complete(hourly):
    assert hourly["hour"].is_unique
    assert (hourly["hour"].diff().dropna() == pd.Timedelta(hours=1)).all()
    assert len(hourly) == 4_415 and int(hourly["in_gap"].sum()) == 318


def test_interpolated_and_stale_never_targets(hourly):
    bad = hourly["si_conc_interpolated"] | hourly["si_conc_stale"] | hourly["hour_frozen"] | hourly["in_gap"]
    assert not (hourly["target_usable"] & bad).any()
    assert int(hourly["si_conc_interpolated"].sum()) == 310
    assert int(hourly["si_conc_stale"].sum()) == 375


def test_stale_runs_keep_first_hour(hourly):
    s = hourly.set_index("hour")
    stale = s.index[s["si_conc_stale"]]
    prev = s["si_conc"].reindex(stale - pd.Timedelta(hours=1))
    assert np.allclose(prev.values, s.loc[stale, "si_conc"].values)  # a stale hour repeats the previous hour


def test_silica_in_physical_range(hourly):
    v = hourly.loc[hourly["target_usable"], "si_conc"]
    assert v.between(0.5, 6.0).all()


def test_gold_shape_and_targets(gold):
    assert len(gold) == 4_092
    assert int(gold["y_0"].notna().sum()) == 3_407
    for k in HORIZONS:
        assert f"y_{k}" in gold


def test_lab_features_respect_delay(gold, hourly):
    """At the end of hour h the newest known lab result is from hour h - delay or earlier."""
    y = hourly.set_index("hour")["si_conc"].where(hourly.set_index("hour")["target_usable"])
    g = gold.set_index("hour")
    known = y.shift(LAB_DELAY_HOURS).ffill().reindex(g.index)
    assert np.allclose(g["si_last"].values, known.values, equal_nan=True)
    # si_last never equals the same-hour target by construction more often than chance would allow
    same = (g["si_last"] == g["y_0"]).mean()
    assert same < 0.05


def test_targets_are_future_shifts(gold):
    g = gold.set_index("hour")
    full = g["y_0"].reindex(pd.date_range(g.index.min(), g.index.max(), freq="h"))
    for k in [1, 3, 6]:
        exp = full.shift(-k).reindex(g.index)
        ok = exp.notna()
        assert np.allclose(g.loc[ok, f"y_{k}"], exp[ok])


def test_process_features_have_no_lab_columns(gold):
    from leakage_audit import process_columns
    cols = process_columns(gold)
    assert not any(c.startswith(("fe_conc", "si_conc", "si_last", "si_mean", "si_prev", "si_trend", "y_")) for c in cols)
    assert len([c for c in cols if c.endswith("_mean")]) == len(PROCESS)
