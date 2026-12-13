# Training and held-out-set pipeline (copied unchanged from the team's working code)

Run from a folder that has `data/inputs/South_African_Real_Acoustics/` (the challenge data) and the VTUAD v1.3.2 archives.
Paths inside these scripts are relative to that folder (`work/...` in the original layout: put these files in `work/`).

1. `python work/convert_vtuad.py`  – converts VTUAD strict WAV archives to minute x 25-band levels exactly like the organisers'
   starter notebook (2-s Hann periodograms, 30 per minute, deci-decade bands) -> `work/vtuad_strict_bands.npz`.
2. `python work/prep_data.py`      – South African minute grids, train/validation split (whole 9-day blocks per recorder,
   station 10 Sea Point validation-only), VTUAD library -> `work/data/prep.npz`.
3. `python work/make_val.py B2 20000 106 work/data/val_B2.npz` – the held-out evaluation set (validation split only).
4. `python work/train.py --recipe B2ma --model old2 --oldtrain 1 --lr 0.002 --steps 18750 --batch 512 --fixed 1200000 --seed S --out work/runs/G3_sS`
   (S = 2..9; one NVIDIA L4, about 16 minutes each).
No step reads Test.csv. The validation split is never used for training or for choosing settings of these eight models.
