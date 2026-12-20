"""A small, file-based model registry.

Each monthly fold of the rolling-origin benchmark is treated as one release of the soft sensor:
version v2017-05 is what the plant would have run during May, trained only on data before
May minus the purge gap, and so on. One extra release, named after the hour after the last record (v2017-09-10), is trained on every usable hour
and is the candidate for the next period.

For each release and horizon k = 0..6 it saves the fitted lab_ridge pipeline (joblib) and its
80 % conformal half-width. registry.json records the training window, features, data hash,
library versions, out-of-time scores and the reference statistics the drift monitor compares
new data against.
"""
import hashlib
import json
import platform

import joblib
import numpy as np
import pandas as pd
import sklearn

from config import CALIB_DAYS, FOLDS, GOLD, HORIZONS, INTERVAL, MODELS, PURGE_HOURS, REPORTS
from soft_sensor import CORE, LAB, load, ridge


def _fit(d, ycol, end):
    tr = d[d["hour"] < end]
    cal_start = end - pd.Timedelta(days=CALIB_DAYS)
    proper, cal = tr[tr["hour"] < cal_start], tr[tr["hour"] >= cal_start]
    med = proper[LAB].median()
    m = ridge().fit(proper[LAB].fillna(med), proper[ycol])
    r = np.abs(cal[ycol].values - m.predict(cal[LAB].fillna(med)))
    q = float(np.quantile(r, min(1, np.ceil((len(r) + 1) * INTERVAL) / len(r))))
    med = tr[LAB].median()
    final = ridge().fit(tr[LAB].fillna(med), tr[ycol])
    return final, q, med, len(tr)


def build() -> dict:
    X = load()
    data_hash = hashlib.sha256(pd.util.hash_pandas_object(X[["hour"] + LAB + CORE], index=False).values).hexdigest()
    bench = json.loads((REPORTS / "soft_sensor.json").read_text())
    P = pd.read_parquet(GOLD / "predictions.parquet")
    releases = [(f"v{pd.Timestamp(a):%Y-%m}", pd.Timestamp(a), pd.Timestamp(b)) for a, b in FOLDS]
    last = X["hour"].max() + pd.Timedelta(hours=1)
    releases.append((f"v{last:%Y-%m-%d}", last, None))
    reg = {"model": "lab_ridge", "features": LAB, "interval": INTERVAL, "purge_hours": PURGE_HOURS,
           "calibration_days": CALIB_DAYS, "data_sha256": data_hash, "sklearn": sklearn.__version__,
           "python": platform.python_version(), "releases": []}
    for name, start, stop in releases:
        out = MODELS / name
        out.mkdir(parents=True, exist_ok=True)
        rel = {"version": name, "in_service_from": str(start), "in_service_to": str(stop) if stop is not None else None,
               "status": "candidate" if stop is None else "retired", "horizons": {}}
        for k in HORIZONS:
            ycol = f"y_{k}"
            d = X[X[ycol].notna()]
            end = start - pd.Timedelta(hours=PURGE_HOURS + k)
            m, q, med, n = _fit(d, ycol, end)
            joblib.dump({"pipeline": m, "fill": med.to_dict(), "features": LAB, "q": q}, out / f"h{k}.joblib")
            h = {"train_end": str(end), "n_train": n, "q80": q, "alpha": float(m[-1].alpha_),
                 "coef": dict(zip(LAB, map(float, m[-1].coef_)))}
            if stop is not None:
                seg = P[(P["k"] == k) & (P["hour"] >= start) & (P["hour"] < stop)]
                e, pe = seg["y"] - seg["lab_ridge"], seg["y"] - seg["persistence"]
                h.update({"test_rmse": float(np.sqrt((e ** 2).mean())), "test_mae": float(e.abs().mean()),
                          "persistence_rmse": float(np.sqrt((pe ** 2).mean())),
                          "coverage": float((e.abs() <= seg["lab_ridge_q"]).mean()), "n_test": int(len(seg))})
            rel["horizons"][str(k)] = h
        ref = X[X["hour"] < start - pd.Timedelta(hours=PURGE_HOURS)]
        rel["reference"] = {"from": str(ref["hour"].min()), "to": str(ref["hour"].max()),
                            "deciles": {c: [float(v) for v in np.quantile(ref[c].dropna(), np.linspace(0, 1, 11))]
                                        for c in CORE + ["si_last"]}}
        reg["releases"].append(rel)
    reg["benchmark_summary"] = [r for r in bench["metrics"] if r["model"] in ("persistence", "lab_ridge")]
    (MODELS / "registry.json").write_text(json.dumps(reg, indent=1))
    for r in reg["releases"]:
        h0 = r["horizons"]["0"]
        print(r["version"], r["status"], h0["n_train"], round(h0["q80"], 3), h0.get("test_rmse"), h0.get("coverage"))
    return reg


if __name__ == "__main__":
    build()
