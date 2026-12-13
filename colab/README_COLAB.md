# Unseen-vessel test on Google Colab

Does the G3 recipe detect vessels it never heard? Four models are trained on Colab, each with a different ~15% of the
vessels hidden from training. Then each model is tested on South African background windows with three kinds of added vessel
sound: recordings it trained on, other recordings of vessels it trained on, and vessels it never heard. The plan and decision
rules were fixed in advance in `PREREGISTRATION.md`.

**From the code archive:** the bundle parts and the notebook (`run_colab.ipynb`) carry South African data and are not shipped.
Rebuild them first: rebuild `work/data/prep.npz` and `work/data/val_B2.npz` with `pipeline/` (top-level `README.md`), copy both
into `colab/kit/data/` (`folds.json` is shipped), then run `python colab/make_bundle.py`; it writes the parts, their checksums
and the notebook from `colab/cells/`.

## Five steps

1. On the Mac, have these files ready: `colab/run_colab.ipynb` and the 8 parts `colab/bundle_unseen.zip.part000` …
   `part007` (72 MB in total, each 9.5 MB or less).
2. Open https://colab.research.google.com, choose **File → Upload notebook** and pick `run_colab.ipynb`. Then choose
   **Runtime → Change runtime type → T4 GPU** (or **L4** if it is offered) and **Save**.
3. Check that the Colab secrets (key icon on the left) include `KAGGLE_USERNAME` and `KAGGLE_KEY`. When Colab asks whether
   the notebook may use them, choose **Grant access**. Without them the run still works, but nothing is saved off the machine.
4. Choose **Runtime → Run all**. The first cell opens a file picker 8 times; pick the part it names each time
   (`…part000`, then `…part001`, …). It checks every part and unpacks them. After that the notebook needs no more input.
5. When the last cell prints the summary, send back that printed summary. The full `results_pooled.json` is also saved in the
   private Kaggle dataset `<your Kaggle username>/vessel-unseen-test`.

## How long it takes

- Cell 4 measures the GPU's speed for 75 seconds, picks the model size by the rule written in advance, and prints when the run
  should finish.
- **T4** (expected ~4,000–5,000 windows/s): reduced size (600,000 windows, 9,375 steps per model), about 18–20 min per model,
  so **≈ 1.5 h** for 4 models plus evaluation. On a slow T4 the rule drops to 3 models.
- **L4** (~9,500 windows/s): G3's full size (1.2 million windows, 18,750 steps), about 17 min per model, so **≈ 1.3 h**.
- Evaluation is about 1–3 min per model.

## If Colab disconnects

Choose **Runtime → Run all** again. Cell 1 skips parts it already has (on a new machine it asks for them again). Cell 3 restores
saved checkpoints from Kaggle. Finished models are skipped, and an interrupted model resumes from its last checkpoint, saved
every 10 min locally and uploaded to Kaggle at most every 15 min. At most ~15 min of training is lost.

## Reading the training log

`val_B2` in the log includes the fold's held-out clips (about 18% of its windows). Those clips are what the experiment measures,
so `val_B2` is expected to be high (~0.08–0.09) and to rise as the model memorises its training clips. The pre-registered gate is
`gate_B2_trained_clips` (logged since the 9 Dec patch, and computed again in cell 6): ≤ 0.0220 at full size, ≤ 0.0238 reduced.

## What goes where

- Off the Colab machine (private Kaggle dataset only): model checkpoints, training logs, `plan.json` and results JSON files.
  The code refuses any other file type and stops uploading if the dataset is not private. No South African data and no bundle
  parts are uploaded.
- The bundle holds South African data under the challenge's terms. `colab/bundle*` is in `.gitignore`; never push or share it.

## Files (for the record)

- `kit/train.py`: copy of vessel-fresh `work/train.py` with additions only. Held-out clips are excluded through `kit/holdout.py`;
  T4 fp16 + GradScaler (bf16 on L4/A100, as G3); a throughput line and test; checkpoint/resume; Kaggle copies (`kit/kagglesync.py`).
  `kit/gen.py` and `kit/model.py` are unchanged copies. gen.py did not need patching, because the exclusion filters the
  generator's passage pool after the generator is built.
- `kit/make_folds.py` → `kit/data/folds.json`: the 4 vessel folds and arms, built deterministically.
- `kit/eval_unseen.py`: `build` creates the paired windows and runs the sanity gate per fold; `analyse` gives the
  pre-registered metrics with vessel-cluster bootstrap CIs.
- `cells/*.py` + `cells.md`: the notebook's cells as plain files. `make_bundle.py` rebuilds the zip, the parts, the manifest
  `bundle_unseen.parts.sha256` and `run_colab.ipynb`.
- `smoke_test.py`: Mac CPU check that no held-out clip is ever drawn for training.
- Data in the bundle: `prep.npz` (identical to vessel-fresh's, sha1 3ec120bc…) and `val_B2.npz` (logging + gate reference).
  `lib_offsets.npz` is not needed: B2ma does not use minute offsets. `val_A2.npz` is left out: G3 used it only for logging, and
  evaluation does not change training.
