# Pre-registration: vessel dose-response (fold 0)

Written 9 Dec 2026 17:11 EST, before any dose model was trained or evaluated, and before the subsets were drawn. Context, already
known when this was written: the unseen-vessel experiment (PREREGISTRATION.md) found a − c = 0.195 [0.158, 0.233], thesis
supported; fold 0 = 0.289. Section 7 (subset output) is added after the deterministic subset draw (no model involved). Nothing
else here is edited once a dose result exists. Results go in a separate file; any deviation is reported as a deviation.

## 1. Question and hypothesis

Does the number of vessels the network hears in training change how well it detects vessels it never heard?
**H1 (dose-response):** unheard-vessel detection falls as the number of training vessels falls.
**H0:** at matched share, unheard-vessel detection does not depend on how many vessels were in training (between 25% and 100%
of fold 0's training vessels).

## 2. Models

- **F0 (100%)**: the existing fold-0 model (B2ma, reduced size: `--fixed 600000 --steps 9375`, seed 0, T4 fp16, 146 training
  vessels, 386 trained clips). Not retrained.
- **D50, D25**: identical command to F0 (`--recipe B2ma --model old2 --oldtrain 1 --seed 0 --batch 512 --lr 0.002 --fixed 600000
  --steps 9375 --eval_every 3125 --val val_B2.npz --holdout_vessels folds.json --fold 0`), plus `--vessel_frac 0.5` or `0.25`
  (`--vessel_seed 20261210`). The only change is which fold-0 training vessels may be drawn. Same seed, so same model
  initialisation and generator seed. Same steps and fixed-set size, so each model sees as many training windows as F0.
  With fewer vessels, each clip is heard more often; this is part of the dose, not a confound to remove.
- **Unchanged by construction:** fold 0's arm-c vessels (26) and their 59 clips; fold 0's 42 arm-b clips stay excluded. The
  uncounted pool (38 clips) is unchanged; asserted in code.

## 3. Vessel subsets (`kit/holdout.py: dose_hulls`)

- Unit = vessel (`hull_id`), drawn from fold 0's 146 training vessels; stratified by vessel class; nested (25% ⊂ 50% ⊂ 100%).
- 50%: round(0.5 × 146) = 73 vessels. Per class, floor(0.5 × n_class) vessels; remaining slots go to the classes with the largest
  fractional part (random tie-break), drawn uniformly within class. 25%: round(0.25 × 146) = 37 vessels, by the same rule against
  the full class counts, drawn from the 50% set only (a class that would get a slot it no longer has passes it on).
- So that the dose in vessels is also a dose in recordings, the draw used is the one of 200 seeded draws (seeds 20261210 + i)
  whose trained-clip fractions are closest to 0.5 and 0.25 (smallest |clips50/386 − 0.5| + |clips25/386 − 0.25|).
- Excluded from training for a dose model = fold 0's exclusions (arm c + arm b clips) + every clip of the dropped vessels.

## 4. Evaluation (`eval_unseen.py build --dose_frac`, then `eval_unseen.py dose`)

- All three models are evaluated on the **same** windows: fold-0 validation backgrounds, ρ ~ U(−20, +10) dB, matched share by
  construction, clean condition, 1,000 windows per arm-c vessel (26,000). Arm assignments use one random stream per arm, so arm
  c, b, bs, E, N and the common arm are identical across models. F0's windows are rebuilt with this code; the earlier fold-0
  window file is not reused.
- Arms: **c** (fold-0 unheard vessels), **a** (trained clips of the vessels in *that* model's training set), **ac** (trained clips
  of the 37 vessels in the 25% set: trained by all three models, identical windows), **b / bs** (arm-b clips and partners,
  analysed only for b vessels the model still trains on), **E**, **N**.
- Gate per model: trained-clip B2 validation windows (that model's trained clips only), threshold 0.0238 (reduced size),
  as in PREREGISTRATION.md. A failing model is reported and the dose decision is not made with it.
- **Primary band:** the share bins in which F0's arm-a detection on these windows is in [0.10, 0.90] (the main pre-registration's
  rule, applied to the 100% model only). Fixed for all three models.

## 5. Primary metric and decision rule

- **det_c(m)** = detection (evidence > 0.5) on arm-c windows in the primary band, for model m ∈ {100, 50, 25}.
- **Contrast:** D = det_c(100) − det_c(25). CI: 95% percentile bootstrap, 2,000 replicates, cluster = vessel (hull), one joint
  resample per replicate applied to all models and arms (arm-c windows are identical across models, so the contrast is paired).
- **Dose-response supported** if D ≥ 0.05, its CI's lower bound > 0, **and** det_c(50) lies between det_c(25) and det_c(100), or
  within 0.03 of the line through them. The line is on a log2 dose axis (25 → 50 → 100 are equal steps), so its value at 50% is
  the mean of det_c(25) and det_c(100).
- **Not supported** if |D| ≤ 0.03 and the CI lies inside ±0.05.
- **Inconclusive** otherwise (reported with the CI; no re-cutting of bins, band or thresholds afterwards).

## 6. Secondary metrics (reported, not decisive)

1. det_c over all clean windows (no band) and per share bin, per model, with CIs; det_c(100) − det_c(50) and det_c(50) − det_c(25).
2. Arm-c share RMSE in the band and overall, per model; RMSE ratios vs the 100% model.
3. a − c gap per model (own training vessels), and ac − c (common vessels; identical windows across models).
4. det_a on the common vessels (ac) per model: does a model that hears fewer vessels detect the vessels it did hear better?
5. Number of training vessels and trained clips per model; gate RMSE per model; false alarms (E, N) per model.
6. b vs bs (unheard vs trained clip of a still-heard vessel), per model, on the retained b vessels.

Limits: one fold, one seed per dose, 26 unheard vessels. A dose effect here is evidence for this recipe at reduced size on a T4,
not a general law.

## 7. Subset output (deterministic; appended after drawing, no model involved)

Drawn 9 Dec 2026 ~17:13 EST on the Mac CPU (`holdout.dose_sets(folds.json, 0)`); chosen seed 20261392 (closest clip fractions).

| model | training vessels | trained clips | fraction of F0's clips | arm-b vessels still trained (of 42) |
|---|---|---|---|---|
| F0 (100%) | 146 | 386 | 1.000 | 42 |
| D50 | 73 | 192 | 0.497 | 25 |
| D25 | 37 | 96 | 0.249 | 14 |

- By class, D50: cargo 20, tug 23, fishing 8, pleasurecraft 7, passengership 5, other 4, sailing 2, tanker 2, dredger 1, rescue 1.
  D25: tug 12, cargo 10, fishing 4, pleasurecraft 4, passengership 2, other 2, rescue 1, sailing 1, tanker 1.
- 25% vessels (also in D50 and F0; the common arm ac): H002, H004, H005, H011, H013, H014, H017, H031, H033, H034, H044, H045,
  H054, H055, H062, H066, H072, H073, H074, H079, H088, H105, H108, H111, H113, H114, H119, H124, H127, H134, H137, H146, H147,
  H155, H159, H162, H171.
- 50% vessels: the 37 above plus H010, H015, H023, H024, H029, H030, H035, H036, H037, H041, H051, H057, H058, H076, H078, H083,
  H089, H090, H094, H099, H101, H115, H118, H121, H123, H126, H133, H136, H138, H148, H152, H158, H167, H168, H175, H176.
- Deviation from the text above: none. The 25% count uses round-half-up (36.5 → 37), as written in section 3.
