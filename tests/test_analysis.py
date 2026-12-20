"""Tests for the benchmark, alarms and model registry. Run after the analysis stages."""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import FOLDS, GOLD, MODELS, PURGE_HOURS, REPORTS  # noqa: E402
from soft_sensor import dm_test, load  # noqa: E402


@pytest.fixture(scope="module")
def preds():
    return pd.read_parquet(GOLD / "predictions.parquet")


@pytest.fixture(scope="module")
def bench():
    return json.loads((REPORTS / "soft_sensor.json").read_text())


def test_predictions_cover_test_blocks_only(preds):
    first = pd.Timestamp(FOLDS[0][0])
    assert preds["hour"].min() >= first
    assert preds["hour"].max() < pd.Timestamp(FOLDS[-1][1])
    assert not preds.duplicated(["hour", "k"]).any()


def test_registry_train_windows_end_before_service(preds):
    reg = json.loads((MODELS / "registry.json").read_text())
    for r in reg["releases"]:
        start = pd.Timestamp(r["in_service_from"])
        for k, h in r["horizons"].items():
            assert pd.Timestamp(h["train_end"]) <= start - pd.Timedelta(hours=PURGE_HOURS + int(k))


def test_saved_models_reproduce_benchmark(preds):
    X = load().set_index("hour")
    for version, fold in [("v2017-05", "2017-05-01"), ("v2017-08", "2017-08-01")]:
        for k in [0, 3, 6]:
            m = joblib.load(MODELS / version / f"h{k}.joblib")
            q = preds[(preds.k == k) & (preds.fold == fold)]
            x = X.loc[q["hour"], m["features"]].fillna(pd.Series(m["fill"]))
            assert np.allclose(m["pipeline"].predict(x), q["lab_ridge"].values, atol=1e-9)


def test_headline_findings(bench):
    M = pd.DataFrame(bench["metrics"]).set_index(["k", "model"])
    for k in range(7):
        assert M.loc[(k, "lab_ridge"), "rmse"] < M.loc[(k, "persistence"), "rmse"]  # lab history beats persistence
        assert M.loc[(k, "lab_proc_gbm"), "rmse"] > M.loc[(k, "lab_ridge"), "rmse"]  # process features hurt
    assert M.loc[(0, "proc_gbm"), "rmse_skill"] < -0.1  # a pure process soft sensor loses to persistence now


def test_intervals_near_nominal(bench):
    I = pd.DataFrame(bench["intervals"])
    assert I.loc[I.model == "lab_ridge", "coverage"].between(0.74, 0.88).all()


def test_leakage_audit_story():
    L = pd.DataFrame(json.loads((REPORTS / "leakage_audit.json").read_text())["results"]).set_index("setup")
    assert L.loc["A", "r2"] > 0.9 and L.loc["C", "r2"] < 0 and L.loc["E", "r2"] < 0


def test_dm_sign():
    rng = np.random.default_rng(0)
    e = rng.normal(size=500)
    s, p = dm_test(0.5 * e, e, 1)
    assert s < 0 and p < 0.01
