"""Build and execute the three project notebooks. Run after run_all.py."""
from pathlib import Path

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks"

SETUP = """import sys, json, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
ROOT = Path.cwd().parent
sys.path.insert(0, str(ROOT / "src"))
import pandas as pd, numpy as np
from IPython.display import Image, display
pd.set_option("display.width", 140); pd.set_option("display.max_columns", 20)
GOLD, SILVER, REP, MODELS = ROOT / "data" / "gold", ROOT / "data" / "silver", ROOT / "reports", ROOT / "models"
FIG = REP / "figures"
def fig(name): display(Image(filename=str(FIG / name), width=860))
def rj(name): return json.loads((REP / name).read_text())"""


def md(s):
    return nbf.v4.new_markdown_cell(s.strip())


def code(s):
    return nbf.v4.new_code_cell(s.strip())


def nb01():
    return [
        md("""
# 01 · Data audit and leakage

**Project question:** how far ahead can an iron-ore flotation plant predict the silica in its concentrate, and how
much do its process sensors actually help?

The data is the public Kaggle set *Quality Prediction in a Mining Process* (Eduardo Magalhães Oliveira, CC0):
737,453 rows of 20-second readings from a reverse cationic flotation plant, March–September 2017, with hourly
lab assays of % iron and % silica in the concentrate. Most published notebooks on it report R² above 0.9.
This notebook shows why that number does not survive contact with time.
"""),
        code(SETUP),
        md("## Bronze → silver → gold"),
        code("""man = json.loads((ROOT / "data" / "bronze" / "_manifest.json").read_text())
{k: v for k, v in man.items() if k != "columns"}"""),
        code("""h = pd.read_parquet(SILVER / "hourly.parquet")
pd.Series({
    "hours on the grid": len(h),
    "hours with no data (gap 16-29 Mar)": int(h.in_gap.sum()),
    "hours with frozen process data": int(h.hour_frozen.sum()),
    "hours with interpolated silica": int(h.si_conc_interpolated.sum()),
    "hours repeating a held silica value": int(h.si_conc_stale.sum()),
    "usable target hours": int(h.target_usable.sum()),
})"""),
        md("""
Three data problems matter more than any model choice:

- **Interpolated lab values.** In 310 hours the "hourly" silica changes inside the hour: it is a straight line
  from one lab result to the next. Those hours already contain the next answer, so they are never used as targets.
- **Held lab values.** 375 hours repeat the previous hour's silica to two decimals, in runs of up to 73 hours.
  Real assays do not do that; the first hour of each run is kept, the repeats are dropped.
- **Timing.** A lab result is assumed to come back one hour after its sample. At the end of hour *h* the control
  room knows the process data up to *h* and lab results up to *h − 1*.
"""),
        code("""fig("fig1_data_quality.png")"""),
        md("""
## The leakage audit

The same gradient-boosting model is scored six ways. A–C use the 20-second rows as most notebooks do; D–F use
hourly features. The time split trains on March–June and tests on July–September.
"""),
        code("""L = pd.DataFrame(rj("leakage_audit.json")["results"]).set_index("setup")
L[["description", "r2", "mae", "n_train", "n_test"]].round(3)"""),
        code("""fig("fig2_leakage_audit.png")"""),
        md("""
**Reading.** Two things make the 0.92: the iron assay (it comes from the same lab sample as the target) and the
random split (180 rows of one hour share one lab value, so the model has seen the answer). With the split in time,
the process sensors alone score **below zero**, worse than predicting the training mean, while simply repeating
the last lab result scores R² 0.31. Adding the known lab history (F) helps, but the lab history is doing the work.
"""),
    ]


def nb02():
    return [
        md("""
# 02 · An honest soft sensor

Five test blocks (May, June, July, August, 1–10 September). Each is predicted by models trained only on earlier
data, with a purge gap of 12 hours plus the horizon. Horizons run from **+0 h** (the current hour, whose lab result
is not back yet) to **+6 h**.

| Model | Inputs |
|---|---|
| Last lab result | newest known silica, carried forward |
| Soft sensor (lab history) | ridge on newest result, 6 h and 24 h means, 3 h trend, age of result |
| + 9 process means | the same plus amina, starch, pH, density, pulp flow, air, level, feed grades |
| + all 119 process features | gradient boosting on lab history plus every hourly process statistic |
| Process sensors only | gradient boosting on process features, no lab input: the classic soft sensor |
"""),
        code(SETUP),
        code("""B = rj("soft_sensor.json")
M = pd.DataFrame(B["metrics"])
M.pivot(index="k", columns="model", values="rmse")[["persistence", "lab_ridge", "lab_core_ridge", "lab_proc_gbm", "proc_gbm"]].round(3)"""),
        code("""M.pivot(index="k", columns="model", values="rmse_skill")[["lab_ridge", "lab_core_ridge", "lab_proc_gbm", "proc_gbm"]].style.format("{:+.1%}")"""),
        code("""fig("fig3_skill_by_horizon.png")"""),
        md("""
**Diebold–Mariano tests** compare squared errors hour by hour with a HAC variance (negative = first model better).
"""),
        code("""pd.DataFrame(B["dm_tests"]).pivot(index="k", columns=["model", "vs"], values="p").round(3)"""),
        md("""
## Intervals

Split-conformal: the model is refitted without the last 21 days of its training window, its absolute errors on
those 21 days set the 80% half-width.
"""),
        code("""pd.DataFrame(B["intervals"]).pivot(index="k", columns="model", values="coverage").style.format("{:.0%}")"""),
        code("""fig("fig4_replay_example.png")"""),
        md("""
**Reading.** The lab history beats the last lab result by 8% (RMSE) this hour and by 24% six hours out, and its
intervals hit close to their 80% target. Every process input makes it worse, significantly so for the full feature
set at every horizon. The pure process soft sensor loses to persistence by 28% now and only edges past it after
3 hours, when everything is close to guessing the mean. The replay above shows the limit: a ridge forecast
regresses toward normal, so inside an off-spec episode it is too optimistic.
"""),
    ]


def nb03():
    return [
        md("""
# 03 · Alarms, drift and the model registry
"""),
        code(SETUP),
        md("""
## Off-spec alarms

Spec: 3.0% silica. Each alarm is tuned to flag 10% of in-spec hours, so models that regress to the mean are not
penalised for it. *Onset* = an hour above spec whose previous hour was in spec.
"""),
        code("""A = rj("alarms.json")
R = pd.DataFrame(A["rows"])
print(A["n_offspec_hours"], "off-spec hours of", A["n_test_hours"], "in", A["n_onsets"], "episodes")
R.pivot(index="k", columns="model", values="onset_recall_far10").round(3)"""),
        code("""fig("fig5_alarms.png")"""),
        md("""
**Reading.** Once an episode has started, the lab history keeps the alarm on. Before it starts, no model sees it:
two to three hours ahead the best alarm catches about one onset in five, twice a random alarm, and the process-only
model is no better than random.

## Why the process sensors do not travel
"""),
        code("""Dr = rj("drift.json")
pd.DataFrame(Dr["corr"]).T.round(2)"""),
        code("""fig("fig6_drift_correlation.png")"""),
        code("""pd.DataFrame(Dr["psi_vs_mar_apr"]).T.round(2)"""),
        md("""
Within a month, no sensor correlates with silica beyond |r| 0.36, and every one changes sign at least once.
At the same time the operating window moves (PSI far above 0.25 for most variables). A model fitted on March–June
learns relationships that no longer hold in July. The steadiest signal, more amina with more silica, is most likely
the operators reacting to high silica: a feedback loop, not a lever.

## Model registry

Each monthly fold is stored as a release, with its training window, data hash, conformal half-width, out-of-time
scores and the reference deciles the drift monitor compares new data against.
"""),
        code("""reg = json.loads((MODELS / "registry.json").read_text())
pd.DataFrame([{"version": r["version"], "status": r["status"], "from": r["in_service_from"],
               "n_train": r["horizons"]["0"]["n_train"], "q80": round(r["horizons"]["0"]["q80"], 3),
               "rmse_now": r["horizons"]["0"].get("test_rmse"), "persistence_now": r["horizons"]["0"].get("persistence_rmse"),
               "coverage_now": r["horizons"]["0"].get("coverage")} for r in reg["releases"]]).round(3)"""),
        code("""import joblib
m = joblib.load(MODELS / "v2017-08" / "h0.joblib")
pd.Series(m["pipeline"][-1].coef_, index=m["features"]).round(3)"""),
        md("""
## Limits

One plant, six months, anonymised data with no operating log. The one-hour lab delay is an assumption. Alarm
thresholds at a fixed false-alarm rate are set on the pooled test predictions, which flatters every model alike.
The correlations above are associations, not causes.
"""),
    ]


def build():
    NB.mkdir(exist_ok=True)
    ep = ExecutePreprocessor(timeout=600, kernel_name="python3")
    for name, cells in [("01_data_audit_and_leakage", nb01()), ("02_soft_sensor_benchmark", nb02()),
                        ("03_alarms_drift_registry", nb03())]:
        nb = nbf.v4.new_notebook()
        nb["cells"] = cells
        nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
        ep.preprocess(nb, {"metadata": {"path": str(NB)}})
        nbf.write(nb, NB / f"{name}.ipynb")
        errs = sum(1 for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", []) if o.get("output_type") == "error")
        print(f"notebook {name}: {errs} errors")


if __name__ == "__main__":
    build()
