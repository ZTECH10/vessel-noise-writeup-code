# Notebook cells (paste in order; each is a plain .py file in colab/cells/)

- `cells/cell01_upload.py` (40 lines): Cell 1 - upload the bundle parts (one file per dialog), reassemble, verify sha256, unzip. Safe to re-run.
- `cells/cell02_setup.py` (12 lines): Cell 2 - packages and GPU check. Kaggle client pinned (2.2.5 + six); torch/numpy = Colab's (vessel-fresh used torch 2.15).
- `cells/cell03_kaggle.py` (24 lines): Cell 3 - Kaggle credentials from Colab secrets (env vars only; never printed or saved), restore earlier work if any.
- `cells/cell04_plan.py` (25 lines): Cell 4 - 75-s throughput test, then the pre-registered size rule; the plan is fixed once (plan.json) and reused on re-runs.
- `cells/cell05_train.py` (20 lines): Cell 5 - train the fold models one after another. Re-run after a disconnect: finished folds are skipped, the running one
- `cells/cell06_eval.py` (14 lines): Cell 6 - per fold: sanity gate + paired evaluation windows (eval_unseen.py build), then that fold's analysis. Re-run safe.
- `cells/cell07_pooled.py` (15 lines): Cell 7 - pooled pre-registered analysis over the folds that pass the gate; saved locally and to Kaggle. Prints the summary to send back.

Bundle: 8 parts of <= 9.5 MB, total 72,242,908 bytes; manifest `bundle_unseen.parts.sha256`; zip sha256 2ee09675165ac01b963af060182dc1537c89ff91d06286ab20d22a365b00c5d3.

## Patch of 9 Dec (after the first T4 run)
`kit_patch.zip` (27,118 bytes, sha256 57ed064c…0c85) holds `kit/train.py` (pool assertions + the fold's trained-clip gate logged
at every EVAL as `gate_B2_trained_clips`; training itself unchanged) and `kit/diag_valb2.py`. The 8 bundle parts are unchanged.
- `cells/patch01_apply.py`: upload kit_patch.zip and unpack it over the kit (run once per VM, after cell 1).
- `cells/patch02_diag.py`: per finished fold, val_B2-style RMSE split into trained-clip / unheard-vessel / unheard-clip windows,
  fp32 vs autocast.
Note: `val_B2` in the training log contains each fold's held-out clips (~18% of windows) and is NOT the gate.

## Dose-response patch (9 Dec, 17:16 EST; PREREGISTRATION_DOSE.md)
`dose_patch.zip` (27,118 bytes, sha256 57ed064c…0c85): kit/train.py (+`--vessel_frac`), kit/holdout.py (nested class-stratified
vessel subsets), kit/eval_unseen.py (`build --dose_frac`, per-arm random streams, common arm `ac`; `dose` subcommand),
kit/kagglesync.py (allows d50_/d25_ files), kit/diag_valb2.py, cells/dose02_train.py, cells/dose03_eval.py, PREREGISTRATION_DOSE.md.
Paste in the live session (after cells 1-3 if the VM is new):
1. `dose_cells/dose01_apply.py` (full text; uploads and checks the patch)
2. `exec(open('/content/vessel_unseen/cells/dose02_train.py').read())`   (D50 then D25, ~16 min each on T4)
3. `exec(open('/content/vessel_unseen/cells/dose03_eval.py').read())`    (3 builds + dose analysis; prints the summary)

## Dose fix (9 Dec; after "arm c windows differ between dose models")
`dose_fix.zip` (12,548 bytes, sha256 80f0d4c6…f366): kit/eval_unseen.py (`dose_build`: shared arms rendered once, every model
scores the same tensors, arm a per model in the same pass, sha256 of shared inputs stored; `dose_check`; NaN-safe comparison)
and cells/dose04_fix.py. Paste: `dose_cells/dosefix01_apply.py` (full text), then
`exec(open('/content/vessel_unseen/cells/dose04_fix.py').read())`.

## Fresh-VM dose rerun (10 Dec 00:20; F0 not retrained)
Upload (one dialog, select all 11; order does not matter): colab/bundle_unseen.zip.part000 … part007, colab/fresh/fresh_patch.zip,
colab/fresh/f0_model.pt.part000, colab/fresh/f0_model.pt.part001 (sha256 list: colab/fresh/MANIFEST.sha256).
1. paste `dose_cells/fresh01_upload.py` (full text)   2. `exec(open('/content/vessel_unseen/cells/fresh02_setup.py').read())`
3. `exec(open('/content/vessel_unseen/cells/fresh03_run.py').read())`  - trains D50, D25, dose_build, dose; downloads d50/d25 model
zips as soon as each exists and the final dose_results_*.zip BEFORE printing the summary; Kaggle too if the secrets are accessible.

## Leave-station-out (10 Dec; PREREGISTRATION_STATION.md)
Upload (one dialog, select all 9): colab/bundle_unseen.zip.part000 … part007 and colab/station/station_patch.zip
(sha256 list: colab/station/MANIFEST.sha256).
1. paste `dose_cells/station01_upload.py` (full text)   2. `exec(open('/content/vessel_unseen/cells/station02_setup.py').read())`
3. `exec(open('/content/vessel_unseen/cells/station03_run.py').read())` - trains R + 6 leave-station-out models (~16 min each on
   T4), downloads each model + gate + group result as soon as it exists; at the end (finally) pools and downloads
   station_results_*.zip BEFORE printing the summary; Kaggle too if the secrets are accessible.
