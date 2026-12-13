# Pre-registration: two interpretability checks on the 8-model ensemble (G3)

Written 2026-12-10 10:45 (laptop clock), before either script was written or run. Committed on its own before any result
exists; results go to `results/interp_level_shape.json` and `results/interp_minutes.json` and are compared with the rules below
without changing them. Any departure is listed under "Departures" in the result file and in `CHANGELOG.md`.

## Common set-up
- **Models**: all 8 G3 models, test-time flip averaging exactly as `wu.model.predict`. Ensemble share = mean of the 8 shares;
  evidence = mean of the 8 presence probabilities; detected = evidence > 0.5 (the paper's rule).
- **Network reading vs bookkeeping.** The window share is an energy-weighted average of the network's per-cell passage
  fraction f: share = Σ f·E / Σ E. A perturbation can move the share in two ways: (i) it changes the weights E (a tilt
  re-weights bands; hiding a minute drops its cells), which also moves the true share; (ii) it changes f, the network's
  reading. We report the total change and split it: Δ_net = share(f', E') − share(f, E') (reading), Δ_mech = share(f, E') −
  share(f, E) (bookkeeping). For a constant level change E' = E, so Δ_net is the whole change.
- **Inputs, a known fact about the architecture** (`wu/model.py`, `features_old`): of the six input channels, five are
  unchanged by adding a constant to every cell (band change over minutes, band balance, cell vs broadband, mask, observed
  minutes); only channel 5, the absolute broadband level (bb − 80)/20, sees it. A smooth tilt leaves channel 1 (each band's
  change over minutes) unchanged and alters channels 2 and 3. So check 1 asks how much the network leans on the absolute
  level channel versus the band balance, given that it can always read each band's change over time.
- **Data.**
  H: 6,000 windows drawn at random (numpy seed 0) from the held-out set `work/data/val_B2.npz` (20,000 mixtures).
  H': 3,000 fresh held-out mixtures from `pipeline/gen.py` (recipe B2 as for val_B2, split 'val' = held-out blocks only, CPU,
  seed 4040), keeping each cell's added-passage fraction and the passage's vessel (hull) id. val_B2 does not store the
  passage energy per cell, which a tilt's true share and the minute analysis need.
  S: 2,000 fresh held-out mixtures with exactly one added passage (same generator and recipe, p_passage = 1, one passage per
  window, seed 4141), only windows with all 15 minutes observed, keeping per-cell passage fraction and vessel id.
  R: the 690 real windows with evidence > 0.5 in `results/real_windows_G3.parquet`, grids loaded as in
  `scripts/20_event_bands.py` (bands above Nyquist blanked).
- **Intervals**: 95% percentile bootstrap, 1,000 resamples. H: windows. H' and S: vessel clusters (windows sharing a hull
  id resampled together; windows without a passage are their own cluster). R: station-days (437). Ratios are bootstrapped
  with numerator and denominator from the same resample.
- **Compute**: NT = 2 threads, < 1.5 GB, Apple GPU for the model runs (estimated ≈ 5 min in total), CPU for generation.

## Check 1: level or shape? (`scripts/40_level_shape.py` → `results/interp_level_shape.json`)
Perturbations, applied to observed cells only:
- **Level**: +6, −6, +12, −12 dB added to every cell (shape kept exactly).
- **Tilt**: band b gets s·log10(f_b / 1 kHz) dB with s = +3, −3, +6, −6 dB per decade, then one constant per window restores
  the window's broadband level as the model computes it (10·log10 of the sum over bands of each band's mean energy over
  observed minutes), so the tilt changes shape only. The broadband change a pivot at 1 kHz alone would have caused is
  reported (model-free). Per-band RMS change of a ±6 dB/decade tilt ≈ 4.3 dB, smaller than the 12 dB level change.

Metrics per condition: mean |Δshare| (total), mean |Δ_net|, mean Δshare (signed), Δ detection rate (all windows; with and
without an added passage), mean |Δevidence|, and Δ error vs truth (RMSE after − before). Truth: a level change leaves the
true share unchanged (energy ratio; checked numerically on H'); a tilt changes it to Σ g_b·P / Σ g_b·E_mix (computed on H').
On R: mean Δevidence, mean |Δevidence|, fraction still detected, mean |Δ_net|.

**Decision rule** (primary statistic on H): L = mean |Δ_net| averaged over ±12 dB; T = mean |Δ_net| averaged over ±6 dB/decade.
1. max(L, T) < 0.005 → **NEITHER**: the share is robust to both; the network reads what both keep (each band's change over
   minutes). (0.005 ≈ the 8-model seed spread 0.004 and 0.3× the ensemble RMSE 0.017.)
2. else T/L ≥ 2 with the ratio's CI lower bound > 1 → **SHAPE**.
3. else L/T ≥ 2 with CI lower bound > 1 → **LEVEL**.
4. else → **BOTH**.
Same rule, secondary, on mean |Δevidence| (NEITHER threshold 0.01) on H and on R. On R, "robust" if ≥ 95% of detections stay
detected under every perturbation. If H and R readings differ, we report both and say so.

**Expectation.** Level: small (L ≤ 0.005, detection rate within 1 point at ±12 dB), because only one channel sees it and
training backgrounds span tens of dB across stations. Tilt: larger than level (T between 0.005 and 0.02), because training
tilted the added clips (about ±4 dB across the band range) but never the backgrounds. Most likely reading SHAPE; second
NEITHER. On R, effects larger than on H because many detections sit near 0.5: ≥ 90% still detected at ±12 dB, 80–95% at
±6 dB/decade. Error vs truth: level changes RMSE by < 0.002; ±6 dB/decade by 0.002–0.01.

## Check 2: which minutes drive a window's estimate? (`scripts/41_minute_occlusion.py` → `results/interp_minutes.json`)
On S: peak minute p = the minute with the most added passage energy. Each of the 15 minutes is hidden in turn (all 25 bands
set to missing, the model's own handling of a missing minute). Per (window, minute k): Δshare = s_k − s (primary, as asked),
split into Δ_def = share over the other minutes with the unchanged reading − s (bookkeeping: the minute's cells leave the
average) and Δ_ctx = s_k − that (the network's changed reading of the remaining minutes); the change in the peak minute's own
energy-weighted fraction (k ≠ p); Δtruth and Δ|error|; Δevidence. Reported by offset k − p (−7..+7; |offset| > 7 pooled) and
by whether minute k holds added ship energy (passage fraction > 0 in any band).
On R: the same per minute (observed minutes only, at least 5 observed minutes left), offsets from each window's loudest
minute (broadband); no truth. For a like-for-like comparison, S is also summarised relative to its loudest minute.

**Decision rule** (primary: Δ_ctx on S, because Δshare at the peak minute is mostly bookkeeping).
R_ship = mean |Δ_ctx| over non-peak minutes holding ship energy at offsets ±1..±3 ÷ mean |Δ_ctx| over minutes without ship
energy. Q = the same ratio for the change in the peak minute's own fraction.
- R_ship ≥ 2 with CI lower bound > 1, and Q ≥ 2 with CI lower bound > 1 → **USES THE RISE AND FALL** (context minutes
  change how the network reads the passage).
- R_ship < 1.5 and Q < 1.5 → **PEAK ONLY** (hiding a flank minute changes the reading no more than hiding a ship-free
  minute; what changes is bookkeeping).
- else → **WEAK CONTEXT USE**.
On R (and S relative to its loudest minute): near/far ratio = mean |Δ_ctx| at |offset| 1–3 ÷ at |offset| ≥ 5, same thresholds
(≥ 2 with CI > 1: context; < 1.5: local); also the fraction still detected when the loudest minute is hidden.

**Expectation.** |Δshare| largest at offset 0 and falling with |offset|, near zero for ship-free minutes, mostly
bookkeeping. Shuffling the minutes costs only +0.010 RMSE (0.017 → 0.027, `heldout_B2.json`), so order matters a little:
we expect WEAK CONTEXT USE or USES THE RISE AND FALL with R_ship about 1.5–3 and |Δ_ctx| at ±1 ≤ 0.01. On R we expect
near/far > 1 and ≥ 80% of detections to survive hiding the loudest minute.
