"""Paths, column names and fixed choices for the flotation soft-sensor project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
BRONZE = DATA / "bronze"
SILVER = DATA / "silver"
GOLD = DATA / "gold"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
MODELS = ROOT / "models"

RAW_ZIP = RAW / "archive.zip"
RAW_MEMBER = "MiningProcess_Flotation_Plant_Database.csv"
SEED = 20261220

# Source column -> short name
COLUMNS = {
    "date": "hour",
    "% Iron Feed": "fe_feed",
    "% Silica Feed": "si_feed",
    "Starch Flow": "starch",
    "Amina Flow": "amina",
    "Ore Pulp Flow": "pulp_flow",
    "Ore Pulp pH": "pulp_ph",
    "Ore Pulp Density": "pulp_density",
    **{f"Flotation Column 0{i} Air Flow": f"air_{i}" for i in range(1, 8)},
    **{f"Flotation Column 0{i} Level": f"level_{i}" for i in range(1, 8)},
    "% Iron Concentrate": "fe_conc",
    "% Silica Concentrate": "si_conc",
}
FEED = ["fe_feed", "si_feed"]                       # slow assays, constant within an hour
PROCESS = (["starch", "amina", "pulp_flow", "pulp_ph", "pulp_density"]
           + [f"air_{i}" for i in range(1, 8)] + [f"level_{i}" for i in range(1, 8)])
LAB = ["fe_conc", "si_conc"]                        # lab results, one per hour
TARGET = "si_conc"

SAMPLE_SECONDS = 20                                 # 180 samples per hour
# Timing assumption: the label "hour" is the start of the hour; the lab result for the
# sample taken in hour h is known one hour after that hour ends, i.e. at h + 2 h.
# At the end of hour h (decision time) the newest known lab result is therefore h - 1.
LAB_DELAY_HOURS = 1
HORIZONS = list(range(0, 7))                        # 0 = now (current hour), up to 6 h ahead

# Off-spec level for silica in concentrate, used for the alarm analysis.
SPEC_SILICA = 3.0
# A lab value repeated for STALE_RUN_MIN or more consecutive hours is treated as held, not measured:
# the first hour of the run is kept, the repeats are not used as targets or as new lab results.
STALE_RUN_MIN = 3
# Rolling-origin test folds (inclusive start, exclusive end); training uses everything before.
FOLDS = [("2017-05-01", "2017-06-01"), ("2017-06-01", "2017-07-01"), ("2017-07-01", "2017-08-01"),
         ("2017-08-01", "2017-09-01"), ("2017-09-01", "2017-09-10")]
PURGE_HOURS = 12                                    # gap between training and test
CALIB_DAYS = 21                                     # conformal calibration window inside training
INTERVAL = 0.80                                     # prediction-interval coverage
