# How much of the sea's sound is ships? Code for the research write-up

**Easiest start:** open `run_in_colab.ipynb` in Google Colab (File → Upload notebook; CPU runtime) and run it top to bottom.

Code, results and pre-registrations behind our research write-up for the Zindi **Underwater Vessel Noise Challenge by the
French Embassy in South Africa** (O-RANO Team; Zindi: mz000, OM1101): *How much of the sea's sound is ships? What a network built
for the Underwater Vessel Noise Challenge by the French Embassy in South Africa can and cannot tell us about South African hydrophone records.*

The paper is `paper/source.html` with `{{placeholders}}`; `scripts/04_build_pdf.py` fills every placeholder from a file in
`results/` (none is typed by hand) and prints the PDF with headless Chrome. Each `results/` file is written by one script
below. Code: MIT (`LICENSE`). Data keep their own licences (`DATA_LICENCES.md`).

## What you need

| Item | Where | Needed for |
|---|---|---|
| Python 3.12 + `requirements.txt` (pinned) | `python -m venv .venv && .venv/bin/pip install -r requirements.txt` | everything |
| Google Chrome or Chromium | any install; pass `--chrome <path>` | the PDF only |
| South African data (`South_African_Real_Acoustics`) | Zindi challenge page → Data tab (sign in, accept the rules). **Not redistributed here**: its README grants no right to redistribute | every real-data step, the held-out set, training |
| VTUAD (rebuilt) v1.3.2 | https://doi.org/10.5281/zenodo.23037895 (CC BY 4.0; recordings from Ocean Networks Canada) | rebuilding the training mixtures and the held-out set |
| Ocean Networks Canada, Oceans 3.0 hydrophone audio and AIS logs 2016–2017 | https://doi.org/10.17616/R3RW43 (CC BY 4.0; free account) | nothing to rerun here: the audio reaches us through VTUAD, and the AIS log was used once to audit VTUAD's labels (counts in `results/ais_audit_counts.json`) |
| Global Fishing Watch `public-global-presence`, GFW API v3 | https://globalfishingwatch.org/our-apis/ (CC BY-NC 4.0, "Powered by Global Fishing Watch"); free API token | the AIS check, Figure 5d–e |
| Natural Earth 1:10m coastline | public domain; extract shipped in `wu/` | maps |
| Trained weights: 21 models | Hugging Face dataset, **link provided at the challenge close** (13 Dec 2026) | every step that runs a model |

No South African AIS in training; Global Fishing Watch AIS used only to check results. No pretrained models. No step reads the
challenge's `Test.csv`.

**The 21 models** (PyTorch `model.pt`, 11 MB each; `WEIGHTS.md` describes the network and recipe): 8 write-up models `G3_s2` …
`G3_s9` (one NVIDIA L4, about 16.5 min each; logs `results/train_logs/`); 4 vessel hold-out models `F0`–`F3` (each with ~15% of
vessels hidden; Colab T4); 2 fewer-vessel models `D50`, `D25` (fold 0 with 50% and 25% of the training vessels); 7
leave-station-out models (`R` with every station, and one per left-out station group; Colab T4). Put the eight G3 models in
`weights/G3_s2/model.pt` … `weights/G3_s9/model.pt`; the Colab models go where the Colab cells look (below).

## Quick path: no South African data, no weights, no GPU (< 1 min on a laptop CPU, < 0.5 GB)

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt && source .venv/bin/activate
bash tools/quick_path.sh            # add --chrome "/path/to/chrome" if Chrome is not in a standard place
```
It re-derives what needs only shipped files and checks it against the shipped copies: the pre-registered round-1 rules
(`scripts/21_round1_rules.py` → `results/round1_rules.json`, Table A2), the unseen-vessel fields of Table 2 from the Colab result
(`scripts/32_unseen_adapter.py`), and two figures not in the PDF (`scripts/42_fig_interp.py`, `scripts/gfw_fig.py`). Then it
rebuilds the paper (`paper/writeup.html`, and `paper/writeup.pdf` if Chrome is found) from `results/paper_numbers.json`, the
values `scripts/04_build_pdf.py` computed from `results/`, with the shipped figures. Every other result needs the data below.

## Full reproduction (from the archive root)

```bash
export SA=/path/to/South_African_Real_Acoustics NT=2          # NT = CPU threads
RUNS="weights/G3_s2 weights/G3_s3 weights/G3_s4 weights/G3_s5 weights/G3_s6 weights/G3_s7 weights/G3_s8 weights/G3_s9"
```
Hardware: a laptop (we used an Apple-silicon Mac; NT=2, every step < 1.5 GB). Model steps use the Apple GPU (`--device mps`)
when present, otherwise the CPU; CPU and Apple GPU agree to 3e-7 in the share (`results/device_check.json`). Every script fixes
its seed. Times are for that laptop; "minutes" means a step we did not time separately.

**Step 0. Held-out set and pipeline file** (`pipeline/`; needs SA + VTUAD). Paths: `SA` and `WORK` (default `work/`).
1. `python pipeline/convert_vtuad.py vtuad/ work/vtuad_strict_bands.npz` (VTUAD archives downloaded into `vtuad/`; CPU, minutes)
2. `python pipeline/prep_data.py` → `work/data/prep.npz` (train/held-out split: 9-day blocks per recorder, ~15% held out, Sea Point held out entirely)
3. `python pipeline/make_val.py B2 20000 106 work/data/val_B2.npz` (made on a GPU; a CPU rebuild draws a different, equally valid sample)
4. Training, only if you do not download the weights: `python pipeline/train.py --recipe B2ma --model old2 --oldtrain 1 --lr 0.002 --steps 18750 --batch 512 --fixed 1200000 --seed S --out work/runs/G3_sS` for S = 2 … 9 (one NVIDIA L4, ~16.5 min each)

**Step 1. Blocks and window identifiers** (seconds): `python scripts/00_blocks.py --data $SA --prep work/data/prep.npz --val work/data/val_B2.npz` → `results/blocks.csv`, `results/heldout_windows.csv`

**Step 2. Real data, every 15-minute window** (SA + weights; ~18 min Apple GPU, ~1 h CPU, 1.5 GB; `--quick`: every 20th window):
`python scripts/01_infer_real.py --data $SA --runs $RUNS --out results/real_windows_G3.parquet`, then
`python scripts/09b_window_features.py --data $SA` (model-free features → `results/window_features.parquet`; minutes).
`real_windows_G3.parquet` (from 01_infer_real.py) feeds most steps below; it is not shipped because it carries South African levels.

**Step 3. Held-out mixtures** (val_B2 + weights; ~20 min Apple GPU):
`python scripts/02_heldout_eval.py --val work/data/val_B2.npz --runs $RUNS --out results/heldout_B2.json --preds_out results/heldout_preds.npz`

| Paper item | Command (after steps 0–3) | Runtime, hardware |
|---|---|---|
| Table 1 (errors, baselines, block bootstrap) | `python scripts/02c_heldout_blocks.py --val work/data/val_B2.npz --preds results/heldout_preds.npz --prep work/data/prep.npz`; `python scripts/26_train_world.py --runs $RUNS` | minutes, CPU/Apple GPU |
| Table 2 (unheard vessels, fewer vessels) | Colab (below), then `python scripts/32_unseen_adapter.py --pooled colab/results/results_pooled.json` | Colab T4: ~1.5 h + ~40 min; adapter: seconds |
| Table A1 (records per station, quality control) | `python scripts/22_qc_spectra.py --data $SA` | minutes, CPU |
| Table A2 (every check on the real detections) | `python scripts/03b_real_split.py; python scripts/05_weekly_cycle.py; python scripts/25_weekly_mde.py; python scripts/06_passage_shape.py --data $SA; python scripts/08_edge_artefacts.py --data $SA; python scripts/10_tides.py; python scripts/11_metric_weighting.py; python scripts/12_adjacent_blocks.py; python scripts/13_duty_cycle.py --data $SA --runs $RUNS; python scripts/14_recorder_levels.py --data $SA; python scripts/15_self_noise.py --data $SA --runs $RUNS; python scripts/16_season.py; python scripts/17_disagreement.py; python scripts/18_proxy_map.py; python scripts/19_literature.py; python scripts/20_event_bands.py --data $SA --runs $RUNS; python scripts/21_round1_rules.py; python scripts/23_excess_spectra.py; python scripts/24_detection_vs_background.py --data $SA; python scripts/31_station_summary.py --data $SA; python scripts/33_appendix_csv.py` | seconds to a few minutes each, < 1.5 GB (13, 15, 20: short Apple GPU runs) |
| Interpretability checks (PREREG_INTERP.md; Figure 3a) | `NT=2 python scripts/40_level_shape.py --data $SA --runs $RUNS; NT=2 python scripts/41_minute_occlusion.py --data $SA --runs $RUNS` | ≈ 5 min of model runs on the Apple GPU, CPU for generation |
| Station test (Figure 2a, open markers) | Colab (below) → `colab/results/results_station.json`, `colab/results/station_logs/` | Colab T4, 7 models × ~16 min |
| Runtime, memory, model size (Appendix A) | `python scripts/34_runtime_memory.py --val work/data/val_B2.npz --runs $RUNS --device cpu`, again with `--device mps`, then `--merge`; `python scripts/07_device_check.py --val work/data/val_B2.npz --runs $RUNS` | minutes |
| Figure 1 (network diagram) | HTML/CSS inside `paper/source.html`; drawn with the PDF | — |
| Figure 5a–c maps (shipping-band sound L50 − L90, network share, energy rule) | `python scripts/35_pressure_map.py --data $SA` | minutes, < 1.3 GB |
| Figure 5f top strip (shipping-band L50 − L90 by station and month, held-out minutes) | `NT=2 python scripts/37_band_by_month.py --data $SA` | 3 s, < 1.4 GB |
| Figure 5d–e (AIS check, PREREG_GFW.md) | your own GFW API token in `~/.gfw_token.env` (format: `scripts/gfw_api.py`); `python scripts/50_gfw_presence.py --data $SA; python scripts/51_gfw_vs_acoustics.py --data $SA` | download time depends on the API; analysis one recorder at a time, < 1.5 GB |
| Figures 2–5 and A1 (`figures/fig1_ladder.png`, `fig3_listen.png`, `fig3_timeseries.png`, `fig4_maps.png`, `fig5_cases.png`) and the unprinted `figA1_bands.png`, `figA2_gallery.png`, `figA3_months.png`, `fig_schedule_rates.png` | `python scripts/30_figures.py --data $SA --runs $RUNS` (one script draws all; each figure must pass an automatic text-overlap check) | minutes, < 1.5 GB |
| `fig_interp.png`, `fig_gfw.png` (not in the PDF) | `python scripts/42_fig_interp.py; python scripts/gfw_fig.py` | seconds |
| The PDF | `python scripts/04_build_pdf.py --data $SA --chrome "/path/to/chrome"` (stops if a placeholder is unfilled) | seconds |

`scripts/09_nyquist_8321.py` documents the one correction to our first-round predictions (the 12 kHz unit's bands above
Nyquist); step 2 already includes it. `scripts/27_ais_audit_counts.py` needs our earlier pipeline's ONC AIS audit table, which
is not shipped (it holds ONC AIS positions); its counts are in `results/ais_audit_counts.json`.

## Colab experiments (`colab/`; GPU)

Pre-registered in `colab/PREREGISTRATION.md` (unseen vessels), `colab/PREREGISTRATION_DOSE.md` (fewer vessels) and
`colab/PREREGISTRATION_STATION.md` (leave-station-out). `colab/README_COLAB.md` explains the kit. Rebuild `work/data/prep.npz`
and `work/data/val_B2.npz` (step 0), copy both into `colab/kit/data/` (`folds.json` is shipped), run
`python colab/make_bundle.py` (writes the upload parts and `run_colab.ipynb`; they carry South African data, so never share
them), then on a Colab T4: cells 1–7 (`colab/cells/`, ~1.5 h; `patch02_diag.py` writes `diag_f*.json`) for the four vessel
hold-out models; `colab/dose_cells/fresh02_setup.py` + `fresh03_run.py` for D50/D25 and the dose analysis (~40 min);
`colab/dose_cells/station02_setup.py` + `station03_run.py` for the seven leave-station-out models (~2 h). Our runs applied
code patches over an earlier kit (`colab/cells.md` records them); the shipped `colab/kit/` already holds the final code, so the
patch-upload cells are not included. Results and logs: `colab/results/`. With the downloaded weights, the evaluation commands of
`colab/kit/eval_unseen.py` (`build`, `analyse`, `dose_build`, `dose`) and `colab/kit/eval_station.py` rerun without training.

## Numbers marked † (not reproduced by this archive)

The paper marks with † numbers that come from our records of **other model runs**: our earlier pipeline (same network design,
different recipe and models) and other set-ups, plus public-leaderboard scores of files from those runs. Their code, models and
predictions are not part of this write-up, so they cannot be recomputed here. Each one is listed, with its quantity, model
family, condition and source record, in `results/earlier_pipeline_ledger.csv`; `scripts/04_build_pdf.py` stops if a † number
in the text is missing from that ledger. Examples: the earlier pipeline's unheard-vessel errors (0.020 / 0.17 / 0.19), the other
families' leaderboard error 0.046, the rank correlations 0.83 / 0.93 between home and leaderboard errors, and the retraining
spread 0.014–0.026.

## Files

`scripts/` analysis steps · `wu/` model and South African loader (gaps kept as missing, never zero) · `pipeline/` training data,
held-out set and training · `colab/` Colab kit, cells, pre-registrations, results and logs · `results/` every file the paper
reads (`heldout_windows.csv`: recorder and start minute of 17,933 of the 20,000 held-out windows; `blocks.csv`: every 9-day
block; `board.json`: our leaderboard record; `paper_numbers.json`: the filled values) · `figures/` the figures ·
`paper/` source and style · `tools/` quick path · `PREREG_*.md` pre-registrations of the interpretability and AIS checks.
Not shipped: the South African data, anything holding South African minute levels (`*.parquet`, `*.npz`), the weights, the
Global Fishing Watch download, the ONC AIS table.
