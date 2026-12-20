# Model card: flotation silica soft sensor (`lab_ridge`)

## What it does
Estimates the % silica in the iron-ore concentrate of a flotation plant for the current hour (before the lab result
is back) and for each of the next six hours, with an 80 % interval. Intended as decision support for the control room,
next to the lab, not as a replacement for it.

## Inputs
Five features built only from lab results already known at the end of hour *h* (results up to *h − 1*):
newest silica result, mean of the last 6 and 24 known results, change over the last three results, and the age of the
newest result. No process sensor is used: in out-of-time tests every process input made the forecast worse.

## Model
`StandardScaler` + `RidgeCV` (alphas 10⁻¹ … 10⁵), one model per horizon *k* = 0 … 6. Missing inputs are filled with the
training medians stored in the model file. Interval: split-conformal, half-width = the 80 % quantile of absolute errors
on the last 21 days of the training window (model refitted without them).

## Releases (`models/registry.json`)
| Release | In service | Trained on hours before | RMSE now (model / last lab result) | 80 % band hit rate |
|---|---|---|---|---|
| v2017-05 | May | 30 Apr 12:00 | 0.79 / 0.83 | 84 % |
| v2017-06 | June | 31 May 12:00 | 0.67 / 0.74 | 84 % |
| v2017-07 | July | 30 Jun 12:00 | 0.77 / 0.88 | 78 % |
| v2017-08 | August | 31 Jul 12:00 | 0.74 / 0.77 | 78 % |
| v2017-09 | 1–10 Sep | 31 Aug 12:00 | 0.78 / 0.86 | 78 % |
| v2017-09-10 | candidate | all data to 9 Sep | – | – |

Exact figures per horizon are in `models/registry.json` and `reports/soft_sensor.json`.

## Performance (all five test blocks pooled, 2,692 hours)
| Horizon | RMSE, model | RMSE, last lab result | Skill | 80 % coverage |
|---|---|---|---|---|
| +0 h | 0.744 | 0.812 | +8 % | 81 % |
| +1 h | 0.843 | 0.961 | +12 % | 80 % |
| +3 h | 0.933 | 1.134 | +18 % | 82 % |
| +6 h | 0.983 | 1.286 | +24 % | 82 % |

Units: percentage points of silica. Diebold–Mariano tests against the last lab result: p < 0.001 at every horizon.

## Known limits
- **Regresses to normal.** Inside an off-spec episode the forecast is too optimistic. It does not anticipate episode
  starts: at a 10 % false-alarm rate it flags about one onset in five 2–3 hours ahead.
- **Lab delay is assumed** to be one hour. A longer delay lowers every number above.
- **One plant, six months**, anonymised data without an operating log.
- Depends on the lab: if the lab silica itself drifts (new method, new sampling point) the model must be recalibrated.
  The app's drift monitor shows PSI for the newest lab silica for that reason.

## Monitoring
- Rolling 7-day nowcast RMSE against the last-lab-result baseline; retrain if it loses for a week.
- Rolling 7-day 80 % band hit rate; recalibrate if it falls below 70 %.
- PSI of model inputs against the release's training data (deciles stored in the registry).
