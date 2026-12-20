"""Why the process sensors do not travel: the relationship moves month to month.

  1. Monthly correlation of nine core process/feed means with silica in concentrate.
  2. Monthly ridge coefficients (standardised, silica ~ core variables, fitted within each month):
     how often does a variable's sign flip between months?
  3. Population stability index (PSI) of each core variable in each month vs March-April
     (the first training window), the same number the control-room app shows live.
Output: reports/drift.json
"""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

from config import REPORTS
from soft_sensor import CORE, load

LABELS = {"amina_mean": "Amina flow", "starch_mean": "Starch flow", "pulp_ph_mean": "Pulp pH",
          "pulp_density_mean": "Pulp density", "pulp_flow_mean": "Pulp flow", "air_mean_all": "Air flow (mean)",
          "level_mean_all": "Column level (mean)", "si_feed": "% Silica feed", "fe_feed": "% Iron feed"}


def psi(ref, cur, bins=10):
    ref, cur = ref.dropna().values, cur.dropna().values
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref)
    c = np.histogram(cur, edges)[0] / len(cur)
    r, c = np.clip(r, 1e-4, None), np.clip(c, 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r)))


def run() -> dict:
    X = load()
    X = X[X["y_0"].notna()].copy()
    X["month"] = X["hour"].dt.to_period("M").astype(str)
    months = sorted(X["month"].unique())
    corr = {m: {c: float(g[c].corr(g["y_0"])) for c in CORE} for m, g in X.groupby("month")}
    coefs = {}
    for m, g in X.groupby("month"):
        Z = StandardScaler().fit_transform(g[CORE].fillna(g[CORE].median()))
        r = RidgeCV(alphas=np.logspace(-2, 4, 25)).fit(Z, (g["y_0"] - g["y_0"].mean()) / g["y_0"].std())
        coefs[m] = {c: float(v) for c, v in zip(CORE, r.coef_)}
    C = pd.DataFrame(corr).T
    sign_changes = {c: int((np.sign(C[c]).diff().fillna(0) != 0).sum()) for c in CORE}
    ref = X[X["month"].isin(["2017-03", "2017-04"])]
    psis = {m: {c: psi(ref[c], g[c]) for c in CORE} for m, g in X.groupby("month") if m not in ("2017-03", "2017-04")}
    res = {"months": months, "labels": LABELS, "corr": corr, "coefs": coefs, "corr_sign_changes": sign_changes,
           "psi_vs_mar_apr": psis, "psi_bands": {"stable": 0.1, "watch": 0.25}}
    (REPORTS / "drift.json").write_text(json.dumps(res, indent=1))
    print("corr with silica by month\n", C.round(2).to_string())
    print("sign changes", sign_changes)
    print("PSI vs Mar-Apr\n", pd.DataFrame(psis).T.round(2).to_string())
    return res


if __name__ == "__main__":
    run()
