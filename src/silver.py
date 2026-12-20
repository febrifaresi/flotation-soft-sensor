"""Silver: typed, renamed, flagged tables.

process_20s   one row per 20-second sample: short column names, reconstructed timestamp
              (hour + position in the hour x 20 s) and quality flags.
hourly        one row per calendar hour from the first to the last hour (the 13-day gap
              included as empty hours): lab results, feed assays, and data-quality flags.

Findings that shape the cleaning:
- In some hours the lab columns change on every row: they ramp linearly from the previous
  hour's lab value to the next one. Those hours have no lab result of their own, so their
  lab value is set to missing (it would otherwise leak the next hour's result).
- Feed grade is constant within each hour and for long runs of hours: a slow assay carried
  forward. Its run length is kept so models can see how stale it is.
- Whole hours where every process sensor is frozen are flagged (the exact duplicate rows).
"""
import numpy as np
import pandas as pd

from config import BRONZE, COLUMNS, FEED, LAB, PROCESS, SAMPLE_SECONDS, SILVER, STALE_RUN_MIN


def process_20s(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.rename(columns=COLUMNS)
    df["hour"] = pd.to_datetime(df["hour"], format="%Y-%m-%d %H:%M:%S")
    df["k"] = df.groupby("hour").cumcount()
    df["ts"] = df["hour"] + pd.to_timedelta(df["k"] * SAMPLE_SECONDS, unit="s")
    df["dup_row"] = df.duplicated(subset=[c for c in df.columns if c not in ("_row", "k", "ts")], keep="first")
    frozen = df.groupby("hour")[PROCESS].nunique().max(axis=1).eq(1)
    df["hour_frozen"] = df["hour"].map(frozen)
    df["starch_dropout"] = df["starch"] < 100
    cols = ["ts", "hour", "k"] + FEED + PROCESS + LAB + ["dup_row", "hour_frozen", "starch_dropout", "_row"]
    return df[cols]


def hourly(p: pd.DataFrame) -> pd.DataFrame:
    g = p.groupby("hour")
    h = pd.DataFrame({"n_samples": g.size()})
    for c in LAB:
        varying = g[c].nunique() > 1
        h[f"{c}_interpolated"] = varying
        h[c] = g[c].first().where(~varying)
    for c in FEED:
        h[c] = g[c].first()
    h["hour_frozen"] = g["hour_frozen"].first()
    h["starch_dropout_share"] = g["starch_dropout"].mean()
    full = pd.date_range(h.index.min(), h.index.max(), freq="h", name="hour")
    h = h.reindex(full)
    h["in_gap"] = h["n_samples"].isna()
    h["n_samples"] = h["n_samples"].fillna(0).astype(int)
    for c in ["si_conc_interpolated", "fe_conc_interpolated", "hour_frozen"]:
        h[c] = h[c].astype("boolean").fillna(False).astype(bool)
    h["starch_dropout_share"] = h["starch_dropout_share"].fillna(0.0)
    # Feed assay runs: how many hours the current feed value has been unchanged
    change = (h["fe_feed"] != h["fe_feed"].shift()) | h["fe_feed"].isna()
    run = change.cumsum()
    h["feed_run_id"] = run
    h["feed_age_hours"] = h.groupby(run).cumcount()
    # Held lab values: the same silica result repeated hour after hour (runs of up to 73 h)
    si = h["si_conc"]
    run = (si != si.shift()).cumsum()
    run_len = si.groupby(run).transform("size")
    h["si_conc_stale"] = si.notna() & (run_len >= STALE_RUN_MIN) & (si.groupby(run).cumcount() > 0)
    h["target_usable"] = (h["si_conc"].notna() & ~h["hour_frozen"] & (h["n_samples"] >= 170)
                          & ~h["si_conc_stale"])
    return h.reset_index()


def build():
    SILVER.mkdir(parents=True, exist_ok=True)
    raw = pd.read_parquet(BRONZE / "flotation_raw.parquet")
    p = process_20s(raw)
    p.to_parquet(SILVER / "process_20s.parquet", index=False)
    h = hourly(p)
    h.to_parquet(SILVER / "hourly.parquet", index=False)
    print(f"silver  process_20s    {len(p):,} rows; duplicate rows {int(p.dup_row.sum()):,}; "
          f"frozen hours {int(h.hour_frozen.sum())}")
    print(f"silver  hourly         {len(h):,} hours; gap {int(h.in_gap.sum())}; "
          f"interpolated silica {int(h.si_conc_interpolated.sum())}; "
          f"held (stale) silica {int(h.si_conc_stale.sum())}; usable targets {int(h.target_usable.sum()):,}")
    return p, h


if __name__ == "__main__":
    build()
