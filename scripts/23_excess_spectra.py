"""Excess spectrum of an added VTUAD passage, in the same unit as the real-event comparison (R12): each band's excess in the
window (max − median over minutes, dB), held-out mixtures WITH an added passage minus mixtures with none. Two share ranges:
0.05–0.2 (weak, closest to real events' regime) and > 0.2. Bootstrap over held-out 9-day blocks (unplaced windows: one group per
station). Usage: python scripts/23_excess_spectra.py [--val work/data/val_B2.npz]      Output: results/excess_spectra.json
"""
import argparse, json
import numpy as np, pandas as pd

ap = argparse.ArgumentParser(); ap.add_argument('--val', default='work/data/val_B2.npz'); a = ap.parse_args()
rng = np.random.default_rng(0)
v = np.load(a.val); X = v['dB'].astype(np.float64); y = v['share']
with np.errstate(all='ignore'):
    xb = np.nanmax(X, 1) - np.nanmedian(X, 1)                       # windows x 25
W = pd.read_csv('results/heldout_windows.csv').sort_values('window')
grp = np.where(W.minutes_matched > 0, W.station + '|' + W.recorder + '|' + W.block.astype(str), W.station + '|unplaced')
codes, g = np.unique(grp, return_inverse=True)
none = y == 0
out = dict(unit='band excess (max - median over minutes, dB); added-passage windows minus no-passage windows', ranges={})
for name, sel in (('0.05-0.2', (y > .05) & (y <= .2)), ('>0.2', y > .2)):
    diff = np.nanmean(xb[sel], 0) - np.nanmean(xb[none], 0)
    bs = []
    for _ in range(1000):
        pick = rng.integers(0, len(codes), len(codes)); w = np.bincount(pick, minlength=len(codes))[g]
        bs.append(np.nansum(xb[sel] * w[sel, None], 0) / np.maximum((np.isfinite(xb[sel]) * w[sel, None]).sum(0), 1)
                  - np.nansum(xb[none] * w[none, None], 0) / np.maximum((np.isfinite(xb[none]) * w[none, None]).sum(0), 1))
    bs = np.array(bs)
    out['ranges'][name] = dict(n=int(sel.sum()), difference=diff.tolist(), ci95=[np.percentile(bs, 2.5, 0).tolist(), np.percentile(bs, 97.5, 0).tolist()])
out['n_no_passage'] = int(none.sum())
json.dump(out, open('results/excess_spectra.json', 'w'), indent=1)
for k, r in out['ranges'].items(): print(k, r['n'], np.round(r['difference'], 2))
