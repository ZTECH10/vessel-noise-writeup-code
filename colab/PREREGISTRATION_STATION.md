# Pre-registration: what does an unheard station cost the G3 recipe?

Written 10 Dec 2026 10:39 EST, before any model of this experiment was trained or evaluated. Purpose: replace the paper's
earlier-pipeline (†) unseen-station evidence (main route: seen .0168, withheld period .0194, unheard station .0307, ratio
~1.8; `docs/FINDINGS_BATCH.md` item 6) with numbers from the G3 design. Nothing here is edited after a result exists. Results go
in a separate file; any deviation is reported as a deviation.

## 1. Question and expectation

When the training backgrounds never include a station group, how much worse is the share error on that group's held-out time
blocks than for a model that did train on the group (same recipe, same size, same seed)?
**Expectation (earlier pipeline):** a ratio of about 1.7–1.8. **H0:** no cost (ratio about 1).

## 2. Models (all: G3 recipe at the fold models' reduced size)

`--recipe B2ma --model old2 --oldtrain 1 --seed 0 --batch 512 --lr 0.002 --fixed 600000 --steps 9375 --eval_every 3125`
(8 passes), T4 fp16 + GradScaler, all 487 counted clips and all 38 uncounted clips (no vessel holdout).

- **R (reference):** all training stations.
- **S_g (one per group g):** the same command plus `--station_exclude <stations of g>`: the generator never draws a training
  background from those stations (all their recorders). Only the background pool changes. gen.py is unchanged: the exclusion uses
  its existing `station_exclude` setting.

Training order: R, then Richards Bay, St Croix + Bird Island, St Francis, Saldanha, Fish Hoek (+ Sea Point), Durban (largest
evidence first, so a session cut costs the smallest groups first).

## 3. Station groups

Checked in `prep.npz` before writing. Validation (held-out 9-day blocks) starts with ≥ 5 observed minutes; training starts:

| group g | training exclusion | evaluated on (validation blocks) | val starts | train starts removed |
|---|---|---|---|---|
| Richards Bay | 01 | 01 | 155,828 | 837,484 |
| St Croix + Bird Island | 04, 05 | 04, 05 | 52,601 | 246,116 |
| St Francis | 07 | 07 | 43,850 | 287,992 |
| Saldanha | 13 | 13 | 20,790 | 115,026 |
| Fish Hoek (+ Sea Point) | 09, 10 | 09 | 11,512 | 90,387 |
| Durban | 02 | 02 | 5,746 (≈ 4 days) | 38,844 |

- Cape Recife and Riy Banks have no validation blocks, so they are not groups (they stay in every model's training).
- Sea Point has no training data in any model (validation-only station). Its validation windows are a **control** (section 6):
  neither model trained on Sea Point, but R heard its recorder (201650217) at Fish Hoek and S_FishHoek did not.
- **Recorders are reused across stations** (data audit item 29): 8230 at Durban and Riy Banks; 201650217 at Fish Hoek and Sea
  Point; 5344 at Fish Hoek and Saldanha; 6509 and 8321 at Bird Island and St Croix. So, except for St Croix + Bird Island (grouped
  for this reason), leaving out a station does not leave out its hardware. S_Durban still hears unit 8230 at Riy Banks; S_FishHoek
  and S_Saldanha still hear unit 5344 at the other site. The measured cost is therefore that of a new site, possibly with known
  hardware. It is not the cost of an entirely new recording chain.
- Runtime: 7 models × ~16 min (F0 took 15.8 min on the T4) + ~10 min of evaluation + ~5 min of setup ≈ 2.1 h ≤ 2.5 h, so no
  group is dropped.

## 4. Evaluation windows (`kit/eval_station.py`)

- For each group: 16,384 windows built exactly like `val_B2.npz` (recipe B2, validation split; `make_val.py`'s construction) but
  with backgrounds only from the group's evaluation stations (B2's station weights within the group). Clips: all library clips.
  Every model trained on all of them, so only the station differs.
- Built **once per group in one process** and scored by every model available at that moment on the same tensors, in fp32 with
  flip-TTA (as `predict()`). Earlier this week, separate GPU processes produced different windows from the same seed, so the
  models compared here never get separately built windows.
- Each window keeps its background's recorder and start minute. **Day cluster** = (recorder, 1,440-minute day of that
  recorder's clock); sensitivity: 9-day clusters.

## 5. Primary metric and decision rule

- **Per-group ratio** ρ_g = RMSE(S_g) / RMSE(R) on group g's windows (share RMSE over all windows: empty, uncounted-only,
  vessel, vessel + uncounted).
- **Pooled ratio** ρ = geometric mean of ρ_g over the groups whose models pass the gate (each group weighted equally).
- **CI:** 95% percentile bootstrap, 2,000 replicates. Day clusters are resampled with replacement within each group; both models'
  windows are resampled together (paired), and groups are resampled independently.
- **Station transfer cost confirmed** if the pooled CI's lower bound > 1.2.
- **No cost** if the pooled CI lies within [0.9, 1.1].
- **Inconclusive** otherwise. Per-group ratios are reported with their CIs; no decision is made per group.
- **Gate** (gross failure, threshold from PREREGISTRATION.md for the reduced size): each model's single-model RMSE on 8,192
  `val_B2`-style windows from the stations it trained on (validation blocks; R: all stations, i.e. `val_B2`'s construction) must
  be ≤ 0.0183 × 1.3 = 0.0238. If R fails, no decision. If S_g fails, group g is reported but left out of the pooled ratio.

## 6. Secondary (reported, not decisive)

1. Detection (evidence > 0.5) on windows with 0.0099 ≤ true share < 0.05 (vessel present), R vs S_g, with day-cluster CI.
2. False alarms: evidence > 0.5 on windows without a vessel (empty and uncounted-only), R vs S_g.
3. RMSE by window type (empty / uncounted-only / vessel / vessel + uncounted) for R and S_g: where the cost comes from.
4. Mean predicted minus true share for R and S_g (bias: over- or under-counting at an unheard station).
5. Seed and data noise: a final pass builds every group's windows once more and scores all models. The S_h models (h ≠ g) also
   trained on group g, so their RMSE on g, divided by R's, shows how far two models that both heard the station differ. ρ_g is
   read against that spread.
6. Sea Point control (Fish Hoek group): ρ on Sea Point windows (no model trained there; R heard the hardware elsewhere).
7. Ratios with 9-day clusters; pooled ratio of mean squared errors (sum over groups) instead of the geometric mean.

Limits: one seed per model; reduced size (8 passes of 600,000 windows) rather than G3's full size; the ratio is for this
recipe; recorder reuse (section 3) makes this a new-site cost, not a new-hardware cost.

## 7. Output (appended after running; no edits above)

(filled in after the run)

Appended 10 Dec 2026 after the run (`colab/results/results_station.json`; logs in `colab/results/station_logs/`); nothing above was edited.

| group | gate RMSE (≤ 0.0238) | ratio S_g / R (95% CI) | pooled? |
|---|---|---|---|
| durban | 0.0237 (pass) | 1.018 (0.955–1.053) | yes |
| fish_hoek | 0.0230 (pass) | 1.299 (1.222–1.386) | yes |
| richards_bay | 0.0250 (fail) | 1.331 (1.219–1.465) | no |
| saldanha | 0.0227 (pass) | 1.019 (0.991–1.050) | yes |
| st_croix_bird | 0.0243 (fail) | 1.293 (1.192–1.392) | no |
| st_francis | 0.0181 (pass) | 1.467 (1.370–1.572) | yes |

R gate 0.0219 (pass). Pooled ratio (geometric mean over durban, fish_hoek, saldanha, st_francis): 1.186 (1.152–1.216) → **inconclusive** (lower bound below 1.2; not within [0.9, 1.1]). Ratio from summed MSE: 1.311.
Deviation: none in the procedure. Richards Bay and St Croix + Bird Island failed the gate (their training sets lost the most backgrounds), so they are reported but not pooled, as written in section 5.
