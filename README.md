# How far ahead can a flotation plant see its silica?

**An honest soft sensor for iron-ore flotation: the leaderboard R² 0.92 collapses below a naive baseline once time and lab delay are respected.**

[**Live control-room app**](https://flotation-soft-sensor.streamlit.app) · [Deck (PDF)](deck/How%20far%20ahead%20can%20a%20flotation%20plant%20see%20its%20silica.pdf) · [Notebooks](notebooks/)

![Leakage audit](reports/figures/fig2_leakage_audit.png)

## The question
In reverse flotation of iron ore, % silica in the concentrate decides whether the product meets spec, but the lab
reports it hours late. Can the plant's 20-second process sensors fill that gap? The public Kaggle dataset
*Quality Prediction in a Mining Process* (737,453 rows, Mar–Sep 2017) is the standard benchmark, and most published
models on it report R² above 0.9.

## What I found
1. **The 0.92 is leakage.** It needs the iron assay as an input (same lab sample as the target) and a random split of
   20-second rows that share one hourly lab value. Split in time, the same model on process sensors scores
   **R² −0.25**, worse than repeating the last lab result (R² 0.31).
2. **Two silent data problems.** 310 hours of silica are linear interpolations between lab results, and 375 more
   hours repeat a held value for up to 73 hours. Both are removed as targets.
3. **The lab history is the soft sensor.** Across five monthly out-of-time test blocks, a ridge model on known lab
   results beats the last lab result by **8 % RMSE now and 24 % six hours out**, with conformal 80 % intervals that
   hit 80–82 %. Adding process sensors makes it worse at every horizon (Diebold–Mariano).
4. **Nobody sees an episode coming.** At a 10 % false-alarm rate, the best alarm catches about one off-spec onset in
   five two to three hours ahead, twice a random alarm.
5. **Why.** Sensor–silica correlations are weak (|r| ≤ 0.36), change sign between months, and the operating window
   drifts (PSI ≫ 0.25). The steadiest signal, more amina with more silica, looks like operators reacting, not a cause.

![Skill by horizon](reports/figures/fig3_skill_by_horizon.png)

## What is in the repo
```
app/            Streamlit control-room replay (reads app/data and models/)
data/raw/       SOURCES.md (download the Kaggle zip here)
docs/           model card, data notes
models/         model registry: one release per month, joblib files + registry.json
notebooks/      01 data audit & leakage · 02 soft-sensor benchmark · 03 alarms, drift, registry
reports/        JSON results and figures
src/            pipeline: bronze → silver → gold → models
tests/          16 data and analysis tests
run_all.py      rebuilds everything (≈ 1–2 minutes)
```

## Method
- **Bronze → silver → gold.** Raw CSV kept as parquet with SHA-256 manifest; silver flags duplicates, frozen hours,
  the March gap, interpolated and held lab values; gold builds 127 hourly features and targets for +0 … +6 h.
- **Timing.** At the end of hour *h* the control room knows process data to *h* and lab results to *h − 1*.
- **Validation.** Rolling origin over May, June, July, August and 1–10 September; each block predicted by a model
  trained only on earlier data, with a purge gap of 12 h plus the horizon.
- **Models.** Last lab result; ridge on lab history; ridge + 9 process means; gradient boosting with all 119 process
  features; gradient boosting on process features only.
- **Intervals.** Split-conformal, calibrated on the last 21 days before each test block.
- **Registry and monitoring.** Each monthly model is a release with its training window, data hash, scores and
  reference deciles; the app recomputes forecasts from the saved files and shows PSI drift and 7-day model health.

## Run it
```bash
pip install -r requirements.txt
# put archive.zip from Kaggle in data/raw/ (see data/raw/SOURCES.md)
python run_all.py
streamlit run app/app.py
```

## Limits
One plant, six months, anonymised data with no operating log. The one-hour lab delay and the 3.0 % spec are
assumptions. Alarm thresholds at a fixed false-alarm rate are set on pooled test predictions (optimistic for every
model alike). Correlations are associations, not causes.

## Data
Eduardo Magalhães Oliveira, *Quality Prediction in a Mining Process*, Kaggle, CC0.
