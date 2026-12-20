"""Honest benchmark: nowcast (k = 0) and forecasts (k = 1..6 h) of silica in concentrate.

Models (all see only what the control room knows at the end of hour h):
  persistence     the newest lab result
  lab_ridge       ridge regression on the lab history (newest result, 6 h and 24 h means,
                  3-hour trend, age of the newest result)
  lab_core_ridge  lab history + nine process/feed means (reagents, pulp, air, level, feed)
  lab_proc_gbm    lab history + all 119 process features, gradient boosting
  proc_gbm        process features only (a pure soft sensor, no lab input)

Validation: rolling origin over five monthly test blocks (May - Sep 2017); each model is
trained on everything before the block minus a purge gap. Hours without a real lab result
are never used as targets.
Intervals: split-conformal, calibrated on the last CALIB_DAYS of each training window.
Significance: Diebold-Mariano test on squared errors with HAC variance (lag k + 1).

Outputs: reports/soft_sensor.json, data/gold/predictions.parquet
"""
import json

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import CALIB_DAYS, FOLDS, GOLD, HORIZONS, INTERVAL, PROCESS, PURGE_HOURS, REPORTS, SEED, SPEC_SILICA
from leakage_audit import process_columns

LAB = ["si_last", "si_mean6", "si_mean24", "si_trend3", "si_last_age"]
CORE = ["amina_mean", "starch_mean", "pulp_ph_mean", "pulp_density_mean", "pulp_flow_mean", "air_mean_all",
        "level_mean_all", "si_feed", "fe_feed"]


def load() -> pd.DataFrame:
    X = pd.read_parquet(GOLD / "features.parquet")
    X["air_mean_all"] = X[[f"air_{i}_mean" for i in range(1, 8)]].mean(axis=1)
    X["level_mean_all"] = X[[f"level_{i}_mean" for i in range(1, 8)]].mean(axis=1)
    return X


def ridge():
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 5, 25)))


def gbm():
    return HistGradientBoostingRegressor(max_iter=150, learning_rate=0.04, max_leaf_nodes=8, min_samples_leaf=40,
                                         l2_regularization=10.0, random_state=SEED)


def model_specs(X):
    proc = process_columns(X)
    return {"lab_ridge": (LAB, ridge), "lab_core_ridge": (LAB + CORE, ridge),
            "lab_proc_gbm": (LAB + proc, gbm), "proc_gbm": (proc, gbm)}


def fit_predict(make, feats, tr, te, ycol):
    med = tr[feats].median()
    m = make().fit(tr[feats].fillna(med), tr[ycol])
    return m.predict(te[feats].fillna(med))


def dm_test(e1, e2, h):
    """Diebold-Mariano on squared errors; negative statistic = model 1 better."""
    d = e1 ** 2 - e2 ** 2
    n = len(d)
    dc = d - d.mean()
    gamma = [np.dot(dc[: n - l], dc[l:]) / n for l in range(h + 1)]
    var = gamma[0] + 2 * sum((1 - l / (h + 1)) * gamma[l] for l in range(1, h + 1))
    stat = d.mean() / np.sqrt(max(var, 1e-12) / n)
    return float(stat), float(2 * stats.norm.sf(abs(stat)))


def run() -> dict:
    X = load()
    specs = model_specs(X)
    preds = []
    for k in HORIZONS:
        ycol = f"y_{k}"
        d = X[X[ycol].notna()]
        for a, b in FOLDS:
            a, b = pd.Timestamp(a), pd.Timestamp(b)
            end = a - pd.Timedelta(hours=PURGE_HOURS + k)
            tr, te = d[d["hour"] < end], d[(d["hour"] >= a) & (d["hour"] < b)]
            cal_start = end - pd.Timedelta(days=CALIB_DAYS)
            proper, cal = tr[tr["hour"] < cal_start], tr[tr["hour"] >= cal_start]
            out = pd.DataFrame({"hour": te["hour"].values, "k": k, "fold": str(a.date()), "y": te[ycol].values,
                                "persistence": te["persistence"].values})
            for name, (feats, make) in specs.items():
                out[name] = fit_predict(make, feats, tr, te, ycol)
                if name in ("lab_ridge", "lab_core_ridge"):
                    # split conformal: model fit on the proper set, residual quantile on the calibration window
                    r = np.abs(cal[ycol].values - fit_predict(make, feats, proper, cal, ycol))
                    q = np.quantile(r, min(1, np.ceil((len(r) + 1) * INTERVAL) / len(r)))
                    out[f"{name}_q"] = q
            r = np.abs(cal[ycol].values - cal["persistence"].values)
            out["persistence_q"] = np.quantile(r, min(1, np.ceil((len(r) + 1) * INTERVAL) / len(r)))
            preds.append(out)
    P = pd.concat(preds, ignore_index=True)
    P.to_parquet(GOLD / "predictions.parquet", index=False)

    rows, dms, cov = [], [], []
    models = ["persistence"] + list(specs)
    for k in HORIZONS:
        q = P[P["k"] == k]
        pe = q["y"] - q["persistence"]
        for mname in models:
            e = q["y"] - q[mname]
            rows.append({"k": k, "model": mname, "rmse": float(np.sqrt((e ** 2).mean())), "mae": float(e.abs().mean()),
                         "r2": float(1 - (e ** 2).sum() / ((q["y"] - q["y"].mean()) ** 2).sum()),
                         "rmse_skill": float(1 - np.sqrt((e ** 2).mean()) / np.sqrt((pe ** 2).mean())),
                         "mae_skill": float(1 - e.abs().mean() / pe.abs().mean()), "n": int(len(q))})
        for a, b in [("lab_ridge", "persistence"), ("lab_core_ridge", "lab_ridge"), ("lab_proc_gbm", "lab_ridge"),
                     ("proc_gbm", "persistence")]:
            s, p = dm_test((q["y"] - q[a]).values, (q["y"] - q[b]).values, k + 1)
            dms.append({"k": k, "model": a, "vs": b, "dm_stat": s, "p": p})
        for mname in ["persistence", "lab_ridge", "lab_core_ridge"]:
            lo, hi = q[mname] - q[f"{mname}_q"], q[mname] + q[f"{mname}_q"]
            cov.append({"k": k, "model": mname, "coverage": float(((q["y"] >= lo) & (q["y"] <= hi)).mean()),
                        "mean_width": float((2 * q[f"{mname}_q"]).mean())})
    res = {"folds": FOLDS, "purge_hours": PURGE_HOURS, "interval": INTERVAL, "spec_silica": SPEC_SILICA,
           "metrics": rows, "dm_tests": dms, "intervals": cov,
           "n_test_hours_k0": int((P["k"] == 0).sum())}
    (REPORTS / "soft_sensor.json").write_text(json.dumps(res, indent=1))
    M = pd.DataFrame(rows).pivot(index="k", columns="model", values="rmse")[models]
    print("RMSE by horizon\n", M.round(3).to_string())
    print("RMSE skill vs persistence\n", pd.DataFrame(rows).pivot(index="k", columns="model", values="rmse_skill")[models].round(3).to_string())
    print(pd.DataFrame(cov).pivot(index="k", columns="model", values="coverage").round(3).to_string())
    print(pd.DataFrame(dms).round(4).to_string(index=False))
    return res


if __name__ == "__main__":
    run()
