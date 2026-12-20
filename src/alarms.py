"""Off-spec alarms from the out-of-time predictions.

An alarm fires when a model's forecast of silica for hour h + k is above a threshold. Models
regress toward the mean, so comparing them at the spec limit (3.0 %) is unfair: each model is
compared at the threshold that gives the same false-alarm rate (share of in-spec hours flagged),
set on the training period's in-sample... no: set on the pooled test predictions, which is
optimistic for every model alike, and reported as such.

Two questions:
  hour-level  of all off-spec hours, how many are flagged?           (recall at fixed FAR)
  onset       of the hours where the plant TURNS off-spec (previous hour in spec), how many
              were flagged k hours ahead? Persistence cannot see an onset coming by design,
              so this is where a soft sensor would have to earn its keep.
Output: reports/alarms.json
"""
import json

import numpy as np
import pandas as pd

from config import GOLD, REPORTS, SPEC_SILICA

MODELS = ["persistence", "lab_ridge", "lab_core_ridge", "lab_proc_gbm", "proc_gbm"]
FARS = [0.05, 0.10, 0.20]


def threshold_at_far(score, in_spec, far):
    return float(np.quantile(score[in_spec], 1 - far))


def run() -> dict:
    P = pd.read_parquet(GOLD / "predictions.parquet")
    y0 = P[P["k"] == 0].set_index("hour")["y"].sort_index()
    prev = y0.shift(1)
    contiguous = y0.index.to_series().diff() == pd.Timedelta(hours=1)
    onsets = y0.index[(y0 > SPEC_SILICA) & (prev <= SPEC_SILICA) & contiguous]
    rows = []
    for k in sorted(P["k"].unique()):
        q = P[P["k"] == k].copy()
        q["target_hour"] = q["hour"] + pd.Timedelta(hours=k)
        off = (q["y"] > SPEC_SILICA).values
        on_mask = q["target_hour"].isin(onsets).values
        for m in MODELS:
            s = q[m].values
            at_spec = s > SPEC_SILICA
            row = {"k": int(k), "model": m,
                   "at_spec_precision": float((at_spec & off).sum() / max(at_spec.sum(), 1)),
                   "at_spec_recall": float((at_spec & off).sum() / off.sum()),
                   "at_spec_far": float((at_spec & ~off).sum() / (~off).sum())}
            for far in FARS:
                thr = threshold_at_far(s, ~off, far)
                fl = s > thr
                row[f"recall_far{int(far * 100)}"] = float((fl & off).sum() / off.sum())
                row[f"precision_far{int(far * 100)}"] = float((fl & off).sum() / max(fl.sum(), 1))
                row[f"onset_recall_far{int(far * 100)}"] = float(fl[on_mask].mean()) if on_mask.any() else None
                row[f"threshold_far{int(far * 100)}"] = thr
            rows.append(row)
    res = {"spec": SPEC_SILICA, "n_offspec_hours": int((P[P["k"] == 0]["y"] > SPEC_SILICA).sum()),
           "n_test_hours": int((P["k"] == 0).sum()), "n_onsets": int(len(onsets)), "rows": rows,
           "note": "thresholds for a fixed false-alarm rate are set on the pooled test predictions "
                   "(optimistic for every model alike)."}
    (REPORTS / "alarms.json").write_text(json.dumps(res, indent=1))
    R = pd.DataFrame(rows)
    print(R.pivot(index="k", columns="model", values="recall_far10")[MODELS].round(3).to_string())
    print(R.pivot(index="k", columns="model", values="onset_recall_far10")[MODELS].round(3).to_string())
    print(R[R.k.isin([0, 3])][["k", "model", "at_spec_precision", "at_spec_recall", "at_spec_far"]].round(3).to_string(index=False))
    print("onsets", len(onsets), "offspec hours", res["n_offspec_hours"])
    return res


if __name__ == "__main__":
    run()
