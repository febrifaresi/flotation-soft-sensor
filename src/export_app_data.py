"""Export the small files the control-room app reads (app/data). The app also reads models/."""
import json
import shutil

import pandas as pd

from config import GOLD, REPORTS, ROOT
from soft_sensor import CORE, LAB, load

APP_DATA = ROOT / "app" / "data"


def build() -> None:
    APP_DATA.mkdir(parents=True, exist_ok=True)
    X = load()
    cols = ["hour", "y_0", "persistence"] + [c for c in LAB if c != "si_last"] + CORE + ["starch_dropout_share",
                                                                                         "fe_conc_last"]
    X[cols].to_parquet(APP_DATA / "hourly.parquet", index=False)
    P = pd.read_parquet(GOLD / "predictions.parquet")
    keep = ["hour", "k", "fold", "y", "persistence", "persistence_q", "lab_ridge", "lab_ridge_q", "lab_core_ridge",
            "lab_proc_gbm", "proc_gbm"]
    P[keep].to_parquet(APP_DATA / "predictions.parquet", index=False)
    for name in ["leakage_audit", "soft_sensor", "alarms", "drift"]:
        shutil.copy(REPORTS / f"{name}.json", APP_DATA / f"{name}.json")
    meta = {"lab_features": LAB, "core_features": CORE}
    (APP_DATA / "meta.json").write_text(json.dumps(meta, indent=1))
    print("app data:", sorted(p.name for p in APP_DATA.iterdir()))


if __name__ == "__main__":
    build()
