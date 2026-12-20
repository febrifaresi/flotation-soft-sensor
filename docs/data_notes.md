# Data notes

## Source
*Quality Prediction in a Mining Process*, Kaggle, Eduardo Magalhães Oliveira, licence CC0.
File `MiningProcess_Flotation_Plant_Database.csv` (183.8 MB) inside `archive.zip`
(53,386,037 bytes, SHA-256 `fa1fb0c9…6d98e`, recorded in `data/bronze/_manifest.json`).
737,453 rows × 24 columns; decimal commas; one timestamp per hour, repeated for every 20-second sample.

## Columns (short names in `src/config.py`)
| Group | Columns |
|---|---|
| Feed assay | `fe_feed`, `si_feed` (% iron, % silica in the ore feed) |
| Reagents | `starch` (depressant flow), `amina` (collector flow) |
| Pulp | `pulp_flow`, `pulp_ph`, `pulp_density` |
| Columns 1–7 | `air_1..7` (air flow), `level_1..7` (froth level) |
| Lab, concentrate | `fe_conc`, `si_conc` (target) |

## Cleaning (silver)
| Issue | Count | Treatment |
|---|---|---|
| Exact duplicate rows | 1,171 | flagged |
| Hours where every process sensor is constant | 4 | excluded |
| Missing period, 16 Mar 05:00 – 29 Mar 12:00 | 318 hours | excluded |
| Hours with fewer than 170 samples (two hours have 174 and 179) | 0 | rule kept as a guard |
| Silica varying inside the hour (linear interpolation between lab results) | 310 hours | never a target, never a known result |
| Silica identical to the previous hour, in runs of 3+ hours (up to 73 h) | 375 hours | first hour kept, repeats dropped |
| Starch below 100 (dropout) | 3,976 rows / 1,111 hours | kept, share per hour is a feature |

The 20-second timestamp is rebuilt as hour + position × 20 s. Feed assays change only 307 times in six months
(longest run 792 h) and the two feed grades are almost perfectly anti-correlated (r = −0.97).

## Hourly gold table
4,092 hours (gap and frozen hours removed) × 127 features: per-hour mean, standard deviation, last-20-sample mean and
within-hour drift for the 19 process variables; previous-hour and previous-3-hour means; feed grades and age; lab
history features; targets `y_0` … `y_6`. 3,407 hours have a usable `y_0`.

## Assumptions
- Lab results arrive one hour after the sample (`LAB_DELAY_HOURS = 1`). This is not stated in the source.
- Spec limit 3.0 % silica in concentrate (`SPEC_SILICA`), a typical pellet-feed limit used here for illustration.
- Interpolated and held lab values are artefacts of how the dataset was assembled, not plant behaviour. The source
  does not document either.
