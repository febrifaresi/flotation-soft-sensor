"""How much of a typical score on this dataset is leakage?

The same model (gradient boosting, fixed settings) is scored under six set-ups, from the way
this dataset is usually handled to an honest soft sensor:

A  20-second rows, all inputs incl. % Iron Concentrate, random 80/20 split
B  as A without % Iron Concentrate
C  20-second rows, no % Iron Concentrate, split in time (train before 1 Jul 2017)
D  hourly means, no lab inputs, random split
E  hourly, no lab inputs, split in time, lab-free hours only     -> pure process soft sensor
F  hourly, split in time, with lab results known at that moment  -> honest nowcast

Why A and B flatter: the lab value is one number per hour (or a straight line between two
lab results), repeated on 180 rows. A random split puts rows of the same hour in train and
test, so the model just looks the answer up. % Iron Concentrate is the same lab sample.

Writes reports/leakage_audit.json.
"""
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

from config import FEED, GOLD, PROCESS, REPORTS, SEED, SILVER

SPLIT = pd.Timestamp("2017-07-01")


def process_columns(X: pd.DataFrame) -> list:
    """Hourly inputs that need no lab result: sensor summaries, feed assay and its age, hour of day."""
    stats = ("_mean", "_std", "_last20", "_drift", "_mean_lag1", "_mean_prev3h")
    cols = [f"{v}{s}" for v in PROCESS for s in stats if f"{v}{s}" in X.columns]
    return cols + FEED + ["feed_age_hours", "starch_dropout_share", "hour_of_day"]


LAB_COLUMNS = ["si_last", "si_last_age", "si_prev2", "si_prev3", "si_mean6", "si_mean24", "si_trend3", "fe_conc_last"]


def model():
    return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.08, max_leaf_nodes=31,
                                         l2_regularization=1.0, random_state=SEED)


def score(name, desc, y_true, y_pred, n_train, persistence=None):
    out = {"setup": name, "description": desc, "r2": float(r2_score(y_true, y_pred)),
           "mae": float(mean_absolute_error(y_true, y_pred)), "n_train": int(n_train), "n_test": int(len(y_true))}
    if persistence is not None:
        out["persistence_mae"] = float(mean_absolute_error(y_true, persistence))
        out["persistence_r2"] = float(r2_score(y_true, persistence))
    print(f"{name}  R2 {out['r2']:.3f}  MAE {out['mae']:.3f}  ({desc})")
    return out


def run() -> dict:
    p = pd.read_parquet(SILVER / "process_20s.parquet")
    rows = []
    xa = FEED + PROCESS + ["fe_conc"]
    tr, te = train_test_split(p, test_size=0.2, random_state=SEED)
    m = model().fit(tr[xa], tr["si_conc"])
    rows.append(score("A", "20-s rows, incl. % Iron Concentrate, random split", te["si_conc"], m.predict(te[xa]), len(tr)))
    xb = FEED + PROCESS
    m = model().fit(tr[xb], tr["si_conc"])
    rows.append(score("B", "20-s rows, random split", te["si_conc"], m.predict(te[xb]), len(tr)))
    tr, te = p[p["hour"] < SPLIT], p[p["hour"] >= SPLIT]
    m = model().fit(tr[xb], tr["si_conc"])
    rows.append(score("C", "20-s rows, split in time", te["si_conc"], m.predict(te[xb]), len(tr)))

    X = pd.read_parquet(GOLD / "features.parquet")
    X = X[X["y_0"].notna()]
    proc = process_columns(X)
    lab = LAB_COLUMNS
    tr, te = train_test_split(X, test_size=0.2, random_state=SEED)
    m = model().fit(tr[proc], tr["y_0"])
    rows.append(score("D", "hourly, process only, random split", te["y_0"], m.predict(te[proc]), len(tr)))
    tr, te = X[X["hour"] < SPLIT], X[X["hour"] >= SPLIT]
    m = model().fit(tr[proc], tr["y_0"])
    rows.append(score("E", "hourly, process only, split in time", te["y_0"], m.predict(te[proc]), len(tr),
                      te["persistence"]))
    m = model().fit(tr[proc + lab], tr["y_0"])
    rows.append(score("F", "hourly, process + known lab results, split in time", te["y_0"],
                      m.predict(te[proc + lab]), len(tr), te["persistence"]))
    out = {"split_date": str(SPLIT.date()), "results": rows}
    (REPORTS / "leakage_audit.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    run()
