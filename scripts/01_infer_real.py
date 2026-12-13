"""Run the trained ensemble over every valid 15-minute window of the released South African measurements.

Real data only, no labels exist: the output is the model's estimate of the vessel-like energy share per window.
Windows: non-overlapping 15-minute blocks per recorder, at least 5 observed minutes, no rejected minutes (wu.sa_lib).

Usage: python scripts/01_infer_real.py --data <path to South_African_Real_Acoustics> --runs <run dirs> --out results/real_windows.parquet
Each run dir holds model.pt (and log.txt naming the architecture). Threads are capped (env NT, default 4).
"""
import argparse, os, sys, time
import numpy as np, pandas as pd, torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from wu.model import build, predict, feats_for
from wu.sa_lib import load_grids, window_starts, COLS
from wu.realwin import blank_above_nyquist

torch.set_num_threads(int(os.environ.get('NT', 4)))
ap = argparse.ArgumentParser()
ap.add_argument('--data', required=True); ap.add_argument('--runs', nargs='+', required=True)
ap.add_argument('--arch', default='old2'); ap.add_argument('--out', required=True)
ap.add_argument('--batch', type=int, default=2048)
ap.add_argument('--quick', action='store_true', help='keep every 20th window (~6,600 windows; a few minutes on CPU; same ~1.5 GB peak memory for loading)')
ap.add_argument('--no_nyquist_blank', action='store_true', help='round-1 behaviour: feed bands above Nyquist for 12 kHz units')
ap.add_argument('--device', default='mps' if torch.backends.mps.is_available() else 'cpu')
a = ap.parse_args()

models = []
for r in a.runs:
    ck = torch.load(os.path.join(r, 'model.pt'), map_location='cpu', weights_only=False)
    arch = ck.get('args', {}).get('model', a.arch) if isinstance(ck, dict) and 'model' in ck else a.arch
    m = build(arch); m.load_state_dict(ck['model'] if 'model' in ck else ck); m.eval().to(a.device); models.append(m)
print(f'{len(models)} models loaded', flush=True)

rows = []
t0 = time.time()
for g in load_grids(a.data):
    X = g['X']                                   # (minutes, 25) dB, NaN gaps
    starts = window_starts(g)
    starts = starts[np.searchsorted(starts, 0):]
    keep, last = [], -15                         # non-overlapping 15-minute blocks
    for s in starts:
        if s >= last + 15: keep.append(s); last = s
    keep = np.array(keep, int)
    if a.quick: keep = keep[::20]
    if len(keep) == 0: continue
    W = np.stack([X[s:s + 15] for s in keep])    # (n, 15, 25)
    if not a.no_nyquist_blank: W = blank_above_nyquist(W, g['recorder'])   # 12 kHz unit: 6.3/7.9 kHz bands are not acoustic
    for i in range(0, len(W), a.batch):
        dB = torch.from_numpy(W[i:i + a.batch]).to(a.device)
        with torch.no_grad():
            outs = [predict(m, dB) for m in models]
        S = torch.stack([o[0] for o in outs]).float().cpu().numpy(); P = torch.stack([o[1] for o in outs]).float().cpu().numpy()
        E = np.nansum(10 ** (W[i:i + a.batch] / 10), axis=(1, 2)); nobs = np.isfinite(W[i:i + a.batch][:, :, 0]).sum(1)
        lvl = 10 * np.log10(E / np.maximum(nobs, 1))  # mean broadband-summed level per observed minute, source dB convention
        for j in range(len(dB)):
            s = keep[i + j]
            rows.append(dict(station=g['station'], recorder=g['recorder'], t_start=g['t0'] + pd.Timedelta(minutes=int(s)),
                             n_obs=int(nobs[j]), level_db=float(lvl[j]), share=float(S[:, j].mean()), share_sd=float(S[:, j].std()),
                             evidence=float(P[:, j].mean())))
    print(f"{g['station']:>22} {g['recorder'][:28]:<28} windows {len(keep):>7}  ({time.time()-t0:.0f}s)", flush=True)

df = pd.DataFrame(rows); os.makedirs(os.path.dirname(a.out), exist_ok=True); df.to_parquet(a.out)
print(f'saved {len(df)} windows to {a.out} in {time.time()-t0:.0f}s')
