"""Gold: one row per hour = one decision point at the end of that hour.

Everything in a row is information a control room would have at the end of hour h:
- process sensors during hour h (mean, spread, last 20 minutes, drift within the hour),
  and their means over the previous 1 and 3 hours;
- the feed assay currently on record and how many hours old it is;
- lab results up to hour h - LAB_DELAY_HOURS (the newest one already back from the lab),
  carried forward over hours without a result, with their age;
- hour of day (shift pattern).
Targets y_k = lab silica of hour h + k, for k in HORIZONS (missing where the lab has no
real result). The persistence baseline is the newest known lab value.

Output: data/gold/features.parquet
"""
import numpy as np
import pandas as pd

from config import GOLD, HORIZONS, LAB_DELAY_HOURS, PROCESS, SILVER, TARGET


def process_features(p: pd.DataFrame) -> pd.DataFrame:
    g = p.groupby("hour")
    mean = g[PROCESS].mean().add_suffix("_mean")
    std = g[PROCESS].std().add_suffix("_std")
    last = p[p["k"] >= 120].groupby("hour")[PROCESS].mean().add_suffix("_last20")
    first = p[p["k"] < 60].groupby("hour")[PROCESS].mean()
    drift = (p[p["k"] >= 120].groupby("hour")[PROCESS].mean() - first).add_suffix("_drift")
    return pd.concat([mean, std, last, drift], axis=1)


def build() -> pd.DataFrame:
    GOLD.mkdir(parents=True, exist_ok=True)
    p = pd.read_parquet(SILVER / "process_20s.parquet")
    h = pd.read_parquet(SILVER / "hourly.parquet").set_index("hour")
    pf = process_features(p).reindex(h.index)
    X = pf.copy()
    means = pf[[f"{c}_mean" for c in PROCESS]]
    X = X.join(means.shift(1).add_suffix("_lag1"))
    X = X.join(means.rolling(3, min_periods=2).mean().shift(1).add_suffix("_prev3h"))
    X["fe_feed"], X["si_feed"], X["feed_age_hours"] = h["fe_feed"], h["si_feed"], h["feed_age_hours"]
    X["starch_dropout_share"] = h["starch_dropout_share"]
    X["hour_of_day"] = h.index.hour

    # Lab information available at the end of hour h: results of hours <= h - delay
    y = h[TARGET].where(h["target_usable"])
    known = y.shift(LAB_DELAY_HOURS)
    last_known = known.ffill()
    age = known.notna().cumsum()
    age = known.groupby(age).cumcount()  # hours since the newest known result
    X["si_last"] = last_known
    X["si_last_age"] = age.where(last_known.notna())
    X["si_prev2"] = known.shift(1).ffill()
    X["si_prev3"] = known.shift(2).ffill()
    X["si_mean6"] = known.rolling(6, min_periods=1).mean()
    X["si_mean24"] = known.rolling(24, min_periods=3).mean()
    X["si_trend3"] = X["si_last"] - X["si_prev3"]
    fe = h["fe_conc"].where(h["target_usable"]).shift(LAB_DELAY_HOURS)
    X["fe_conc_last"] = fe.ffill()

    for k in HORIZONS:
        X[f"y_{k}"] = y.shift(-k)
    X["persistence"] = X["si_last"]
    X["has_process"] = ~h["in_gap"] & ~h["hour_frozen"]
    X = X[X["has_process"] & X["si_last"].notna()].drop(columns="has_process")
    X.index.name = "hour"
    X.reset_index().to_parquet(GOLD / "features.parquet", index=False)
    n_feat = len([c for c in X.columns if not c.startswith("y_") and c != "persistence"])
    print(f"gold    features       {len(X):,} hours x {n_feat} features; usable y_0 {int(X.y_0.notna().sum()):,}")
    return X


if __name__ == "__main__":
    build()
