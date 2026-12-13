# Pre-registration: does the G3 recipe detect vessels it never heard?

- First version written 9 Dec 2026 ~14:20 EST (single 15% vessel split, 2–4 seeds).
- **Revised 9 Dec 2026 14:50 EST, before any model of this experiment was trained or evaluated** (design upgrade from the main
  session: 4 vessel folds, three arms, sanity gate, AIS exclusion, mechanism analysis, non-ship false alarms, T4/L4 size rule).
  The only things run before this revision: the deterministic fold selection (section 8; no model) and code smoke tests on the
  Mac CPU (G3 seed 2 on 104 windows to exercise the pipeline; G3 heard every vessel, so those numbers say nothing here and are
  not reported as results).
- Sections 1–7 are fixed from now on. Results go in a separate file. Any deviation is reported as a deviation.

## 1. Question and thesis

The write-up model G3 (8 seeds of `old2` trained with recipe B2ma; `vessel-fresh/work/modal_launch.sh`, RESULTS.md 7 Dec) heard
all 487 counted VTUAD vessel clips in training, so we have never measured how well it detects a vessel it has not heard. An
earlier model family (main route, `docs/FINDINGS_BATCH.md` item 7) had error .020 on a trained clip, .171 on a different clip of
a known vessel and .193 on a vessel never seen. That family used another recipe and another model.

**Thesis (H1):** the network recognises the library recordings it was trained on more than it recognises ships. For this recipe,
unheard vessels are detected less often than trained clips at the same added share.
**Null (H0):** at a given added share, detection does not depend on whether the vessel was heard in training.

## 2. Models: G3's recipe, with held-out clips never drawn

- Code: `kit/train.py` = vessel-fresh `train.py` plus the held-out exclusion (`holdout.py`, applied to the generator's
  counted-passage pool after it is built), checkpoint/resume, a T4 fp16 path and a throughput test. `gen.py` and `model.py` are
  byte-identical copies (sha1 f7cd3f92…, 16224513…).
- G3's settings: `--recipe B2ma --model old2 --oldtrain 1 --batch 512 --lr 0.002 --eval_every 6250`, OneCycle over the
  run's steps; bf16 autocast on GPUs with native bf16 (L4/A100, as G3 on the Modal L4); fp16 + GradScaler on a T4.
- **Size rule (fixed before the throughput test).** The notebook times 75 s of training on the assigned GPU (fold-0 settings),
  then fixes the plan once, before any fold trains, and saves it as `plan.json`:
  - **full** (G3 size: `--fixed 1200000 --steps 18750`, 8 passes) if 4 × (full training + 3 min) + 5 min ≤ 120 min;
  - otherwise **reduced** (`--fixed 600000 --steps 9375`, 8 passes) with 4 folds if 4 × (reduced + 3) + 5 ≤ 150 min;
  - otherwise reduced with folds 0–2 only (stated as a deviation from 4 folds).
  On an L4 (~9,500 win/s) this gives full size; on a T4 (~4–5k win/s expected) reduced.
- Fold k trains with seed k. One model per fold.
- **Sanity gate**, per fold, before analysis: single-model share RMSE on 8,192 validation windows built exactly as `val_B2.npz`
  (`make_val.py B2 … seed 106`: recipe B2, validation split) but drawing only the fold's **trained** clips must be ≤ G3's
  single-model 0.0183 × 1.20 = **0.0220** (full size) or × 1.30 = **0.0238** (reduced size). Using `val_B2.npz` itself would put
  the fold's unheard clips (~21% of counted clips) inside the gate, i.e. the outcome being measured. Calibration (Mac CPU, before
  any fold model): G3 seed 2 scores 0.0183 on `val_B2.npz` (first 8,192, matching its training log) and 0.0177 on 2,048 such
  trained-clip windows of fold 0. A failing fold is reported, with its numbers, and left out of the primary analysis.
  `val_B2.npz` RMSE (all clips) is reported for information.

## 3. Folds and arms (by vessel identity)

- Identity = VTUAD `hull_id`. VTUAD v1.3.0's dataset card: the MMSI column was removed and "a persistent pseudonymous
  `hull_id` retains per-hull grouping for split isolation". So vessels are grouped by MMSI, pseudonymised.
- Candidates: the 487 counted clips (lib_kind 0), 172 vessels. The 22 type-0 clips (uncounted in B2ma) belong to 6 other hulls;
  the uncounted pool is unchanged.
- **Folds 0–3:** each holds out a disjoint ~15% of vessels (arm **c**, all their clips). Stratified by class and by clips per
  vessel: vessels sorted by (class, clips, random key) and dealt in blocks of 20 into slots [0,0,0,1,1,1,2,2,2,3,3,3, R×8]
  (R = always trained), each block shuffled; the most clip-balanced of 200 seeded deals is used.
- **Arm b (unheard clips of heard vessels):** in each fold, among vessels that stay in training and have ≥ 2 clips, one clip each
  (never an AIS-flagged clip) is held out, for at most floor(10% × that fold's remaining training clips) vessels, chosen at random.
- **Arm a (trained clips):** clips of the fold's training vessels that the model trained on (vessel chosen uniformly in turn).
  **Arm bs:** a trained clip of the same vessel as the arm-b clip (within-vessel partner).
- **AIS flag:** 17 counted clips have no AIS vessel within 4 km of the hydrophone during the clip (main repo
  `docs/results/ais_check_all.csv`, `mmsi_within_4km == 0`; matched by path, hull ids agree on all 525 rows). They stay in
  training (as in G3). Primary analysis: windows whose arm clip is flagged are dropped; sensitivity: included.
- Script: `kit/make_folds.py` → `kit/data/folds.json` (deterministic; output in section 8).

## 4. Evaluation windows (`kit/eval_unseen.py build`)

- Backgrounds: South African windows from the validation split of `prep.npz` (the ~15% of 9-day blocks never used in
  training, plus Sea Point), with B2ma's station weights and background settings.
- Every window gets one background, one vessel level ρ ~ U(−20, +10) dB (the training range), one uncounted piece, one time flip
  and one set of rendering random numbers (reversal, stretch, crop, onset, edge overhang, envelope, channel). All arms in a window
  share them; only the added clip differs. The vessel clip is scaled so its energy over observed cells = 10^(ρ/10) × the
  background's (+ the piece's, when present): true share = r/(1+r), r = 10^(ρ/10), identical in every arm by construction (the
  code asserts it).
- Arms per window: **c** (unheard vessel; the fold's c vessels cycled with equal counts, clip uniform within vessel), **a**, **b**
  (b vessels cycled), **bs**, **E** (nothing added), **N** (non-ship sound only: the uncounted piece, no vessel).
  400 windows per c vessel per fold (~10,400 per fold).
- Windows where a vessel clip lands only on unobserved cells (share 0) are dropped for that arm.
- **Condition clean** (primary): background + one vessel clip (E and N as false-alarm arms). **Condition uncounted**
  (secondary): background + vessel + the uncounted piece.
- Prediction: the fold model, flip-TTA as in `predict()`, fp32.

## 5. Metrics

- **Detection** = evidence (sigmoid of the presence head) > 0.5.
- Share bins (true share): edges 0.0099, 0.02, 0.05, 0.10, 0.20, 0.35, 0.60, 0.91.
- **Primary band** = the bins in which arm **a**'s pooled detection rate (clean, passing folds) is between 0.10 and 0.90 — the
  bins not saturated at either end. Defined from arm a only, never from a contrast. If none qualifies: all bins.
- **Primary metric:** Δ = detection(a) − detection(c), pooled over passing folds' clean windows in the primary band. The arms
  share windows, so their share distributions match.
- **CI:** 95% percentile bootstrap, 2,000 replicates, cluster = vessel (hull): one multinomial resample of all hulls per
  replicate, applied to every arm and fold (a hull is unheard in one fold and trained in the others).

## 6. Decision rules (clean condition, passing folds)

Primary (c vs a):
- **Thesis supported** if Δ ≥ 0.10 and the CI's lower bound > 0.
- **Thesis rejected** if |Δ| ≤ 0.05 and the CI's upper bound < 0.10, or if Δ ≤ −0.10 with the CI's upper bound < 0.
- **Inconclusive** otherwise (reported with the CI; no re-cutting of bins, band or thresholds afterwards).

Key secondary (b vs c and b vs a, same band):
- **Memorisation of recordings supported** if detection(b) is within ±0.05 of detection(c) and ≥ 0.10 below detection(a).
- **Within-vessel generalisation supported** if detection(b) is within ±0.05 of detection(a) and ≥ 0.10 above detection(c).
- Otherwise neither. CIs reported for b − c, a − b and bs − b (same vessels).

## 7. Secondary metrics (reported, not decisive)

1. Per share bin and arm (a, b, bs, c): detection rate, share RMSE, predicted/true share ratio (mean pred / mean true), with
   vessel-cluster CIs; Δ over all clean windows (no band); RMSE ratios c/a and b/a in the band.
2. False alarms on the same held-out backgrounds: arm E (nothing added) and arm N (non-ship sound only): rate of evidence > 0.5
   (CI clustered by station), mean and 99th percentile of predicted share, per station; AUC of evidence c vs E/N and a vs E/N.
3. Detection by per-window peak-band SNR (max over the 25 bands of added / background energy in the minutes the clip occupies):
   < −10, −10…−5, −5…0, 0…5, 5…10, > 10 dB, arms a, b, c — checks a gap is not a level artefact.
4. **Mechanism:** for every unheard clip (arms c and b), the rms dB distance over the 25 bands between its median spectrum
   (median over minutes of 10·log10 band energy, mean over bands removed) and the nearest clip in that fold's training library.
   AUC that windows refused (evidence < 0.5 at share ≥ 0.1) have a larger distance than detected ones; CI clustered by vessel.
5. Sensitivity: primary and key secondary with the 17 AIS-flagged clips included.
6. The uncounted condition: the same metrics.
7. Per-fold Δ and b reading (500 bootstrap replicates each).

What a "rejected" result would not show: every VTUAD clip comes from the same ONC hydrophone sites, so a model could still be
recognising the library's recording conditions (site noise, hydrophone response) rather than ships. This experiment holds out
vessels and recordings, not sites. It also tests detection on clean South African backgrounds, not on the challenge's test rows,
and it uses a single model per fold, not G3's 8-seed ensemble.

## 8. Fold selection output (deterministic; no model involved)

Run 9 Dec 2026 14:40 EST on the Mac CPU: `python kit/make_folds.py prep.npz vtuad_index.csv kit/data/folds.json`; deal seed
20261265 (most even of 200).

| fold | unheard vessels (c) | their clips | AIS-flagged among them | b clips (vessels) | b cap | trained clips | training vessels |
|---|---|---|---|---|---|---|---|
| 0 | 26 | 59 | 2 | 42 | 42 | 386 | 146 |
| 1 | 26 | 57 | 3 | 43 | 43 | 387 | 146 |
| 2 | 26 | 58 | 2 | 42 | 42 | 387 | 146 |
| 3 | 25 | 63 | 3 | 42 | 42 | 382 | 147 |

- 103 of 172 vessels (60%) are unheard in exactly one fold; 69 are trained in every fold. Of the 7 vessels with more than 8
  clips, 5 are trained in every fold (H001, H009, H065, H111, H148); H114 and H167 are in fold 3's arm c.
- Each fold model trains on 382–387 of the 487 counted clips (G3: 487), ~21% fewer recordings than G3. This is the price of
  measuring unheard clips; it is a deviation from G3's training data, not from its recipe.
- Classes in arm c: fold 0 tug 9, cargo 6, fishing 5, pleasurecraft 4, passengership 1, tanker 1; fold 1 cargo 9, tug 8,
  pleasurecraft 3, passengership 2, fishing 1, other 1, sailing 1, tanker 1; fold 2 tug 9, cargo 6, fishing 4, passengership 2,
  pleasurecraft 2, tanker 2, dredger 1; fold 3 tug 8, cargo 6, fishing 3, other 3, pleasurecraft 2, passengership 1, rescue 1,
  sailing 1.
- Hull lists per fold: `kit/data/folds.json` (`c_hulls`, `b_hulls`, `b_clip_idx`, `exclude_clip_idx`).
