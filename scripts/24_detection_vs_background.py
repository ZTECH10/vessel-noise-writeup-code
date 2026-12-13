"""Detection against background level (detection-range thinking). For each held-out mixture we could place on its recorder
(results/heldout_windows.csv), the background's received level (mean broadband energy per observed minute, as in inference) is
ranked within that recorder's real windows (percentile 0 = its quietest window). Then: share of windows with an added passage
that the evidence score detects (> .5), by background quartile and by added share; false alarms (no passage added) by quartile.
Usage: python scripts/24_detection_vs_background.py --data $SA      Output: results/detection_vs_background.json
"""
import argparse, json, os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from wu.realwin import iter_recorders

ap = argparse.ArgumentParser(); ap.add_argument('--data', required=True); a = ap.parse_args()
W = pd.read_csv('results/heldout_windows.csv', parse_dates=['start']).sort_values('window').reset_index(drop=True)
P = np.load('results/heldout_preds.npz'); ev = P['evidence'].mean(0); y = P['y']; pres = P['present'] > 0
R = pd.read_parquet('results/real_windows_G3.parquet')
W['level'] = np.nan; W['pct'] = np.nan
for gr in iter_recorders(a.data, stations=set(W.station[W.minutes_matched > 0])):
    k = (W.station == gr['station']) & (W.recorder == gr['recorder']) & (W.minutes_matched > 0)
    if not k.any(): continue
    s = ((W.loc[k, 'start'] - gr['t0']) / pd.Timedelta(minutes=1)).astype(int).to_numpy()
    E = np.where(np.isfinite(gr['X']), 10 ** (gr['X'].astype(np.float64) / 10), 0).sum(1); obs = np.isfinite(gr['X'][:, 0])
    ce, co = np.r_[0, np.cumsum(E)], np.r_[0, np.cumsum(obs)]
    lv = 10 * np.log10((ce[s + 15] - ce[s]) / np.maximum(co[s + 15] - co[s], 1))
    ref = np.sort(R.level_db[(R.station == gr['station']) & (R.recorder == gr['recorder'])].to_numpy())
    W.loc[k, 'level'] = lv; W.loc[k, 'pct'] = np.searchsorted(ref, lv) / max(len(ref), 1) * 100
ok = W.pct.notna().to_numpy()
q = pd.cut(W.pct, [0, 25, 50, 75, 100.01], right=False, labels=['0-25', '25-50', '50-75', '75-100']).astype(str).to_numpy()
bins = {'0.01-0.05': (y > .01) & (y <= .05), '0.05-0.2': (y > .05) & (y <= .2), '>0.2': y > .2}
out = dict(placed=int(ok.sum()), by_quartile={})
for lab in ['0-25', '25-50', '50-75', '75-100']:
    m = ok & (q == lab)
    r = dict(windows=int(m.sum()), false_alarm=float((ev[m & ~pres] > .5).mean()), no_passage=int((m & ~pres).sum()))
    for b, sel in bins.items():
        r[f'detect_{b}'] = float((ev[m & pres & sel] > .5).mean()); r[f'n_{b}'] = int((m & pres & sel).sum())
    out['by_quartile'][lab] = r
json.dump(out, open('results/detection_vs_background.json', 'w'), indent=1); print(json.dumps(out, indent=1))
