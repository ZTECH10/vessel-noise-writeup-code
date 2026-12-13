# Trained weights and the held-out set

All 21 trained models (11 MB each, PyTorch `model.pt` holding `{model, args, nparam}`) are too large for the 10 MB code upload.
They are hosted in one Hugging Face dataset, one folder per model:

| models | folders | what | paper |
|---|---|---|---|
| 8 | `G3/G3_s2` … `G3/G3_s9` | the paper's ensemble (full size, seeds 2–9) | everything |
| 4 | `vessel_holdout/F0` … `F3` | vessel hold-out, one reduced-size model per round (`colab/PREREGISTRATION.md`) | Table 2 |
| 2 | `vessel_holdout/D50`, `D25` | fewer training vessels, round 0 with 50% / 25% of its training vessels (`colab/PREREGISTRATION_DOSE.md`; the 100% model is `F0`) | Table 2 |
| 7 | `station_holdout/`: `R`, `S_richards_bay`, `S_st_croix_bird`, `S_st_francis`, `S_saldanha`, `S_fish_hoek`, `S_durban` | leave-station-out: reference and one model per left-out station group (`colab/PREREGISTRATION_STATION.md`) | Section 4, Figure 2 |

Link: https://huggingface.co/datasets/mzidan000/vessel-writeup-weights. In the dataset the folders sit under `G3/` (`G3/G3_s2` … `G3/G3_s9`),
`vessel_holdout/` (`F0`–`F3`, `D50`, `D25`) and `station_holdout/` (`R`, `S_*`). The analysis steps expect `weights/G3_sN/model.pt`:

    mkdir -p weights
    cp -r /path/to/download/G3/G3_s* weights/

The vessel and station models are needed only to rerun the Colab evaluations; pass their paths to those commands. Then follow README.md. The held-out set `work/data/val_B2.npz` is rebuilt from the
challenge data and VTUAD with `pipeline/` (README, "Rebuilding the held-out set"); it is not shared, because it contains South African background levels.

Model: 2,887,106 parameters (3x5 convolution stem, 4 residual blocks, 2-layer transformer across minutes, per-cell output
and presence head). Training: recipe "B2ma" (South African background minutes from the training split + VTUAD v1.3.2 ship
passages converted like the organisers' notebook + 1-3 pieces of non-ship ocean sound in 80% of windows), 1.2 million fixed
mixtures, 18,750 steps x batch 512, AdamW lr 0.002 with one-cycle schedule, seeds 2-9, one NVIDIA L4 (about 9,690 windows/s,
16.4-16.7 minutes per model; logs in results/train_logs/).
