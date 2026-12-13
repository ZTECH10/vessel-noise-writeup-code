"""R12 What carries the real events? (a) Each band's excess in the window (max − median over minutes, dB) for events vs their
matched controls (results/event_controls.csv, rule of scripts/06_passage_shape.py), difference with a 95% interval from
resampling event days. (b) Band hiding on the real events with all 8 models (paper run; --n_models 2 for a quick check): mean change of the evidence score and of the
share when one band is treated as missing (the held-out version is in results/heldout_B2.json).

Pre-registered (CHANGELOG.md, R12): if the top band on real events differs from the synthetic top band (31.6 Hz), real detections
rest on different evidence than synthetic ones.
Usage: python scripts/20_event_bands.py --data $SA --runs <run dirs> [--n_models 8]      Output: results/event_bands.json
"""
import argparse, json, os, sys
import numpy as np, pandas as pd, torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from wu.realwin import iter_recorders, window_keep, stack, blank_above_nyquist, load_models, run_models

torch.set_num_threads(int(os.environ.get('NT', 2)))
ap = argparse.ArgumentParser()
ap.add_argument('--data', required=True); ap.add_argument('--runs', nargs='+', required=True); ap.add_argument('--n_models', type=int, default=8)
ap.add_argument('--device', default='mps' if torch.backends.mps.is_available() else 'cpu')
a = ap.parse_args()
rng = np.random.default_rng(0)
BANDS = ['31.6', '39.8', '50.1', '63.1', '79.4', '100', '125.9', '158.5', '199.5', '251.2', '316.2', '398.1', '501.2', '631', '794.3', '1000',
         '1258.9', '1584.9', '1995.3', '2511.9', '3162.3', '3981.1', '5011.9', '6309.6', '7943.3']
D = pd.read_parquet('results/real_windows_G3.parquet')
F = pd.read_parquet('results/window_features.parquet'); XB = [f'x_b{i:02d}' for i in range(25)]
D = D.merge(F[['station', 'recorder', 't_start'] + XB], on=['station', 'recorder', 't_start'])
P = pd.read_csv('results/event_controls.csv')
ev_idx = P.ev.unique()
C = P.join(D[XB], on='ctl').groupby('ev')[XB].mean().loc[ev_idx]
diff = D.loc[ev_idx, XB].to_numpy(float) - C.to_numpy(float)                       # events x 25
day = (D.station + '|' + D.t_start.dt.strftime('%Y-%m-%d')).loc[ev_idx].to_numpy()
codes, g = np.unique(day, return_inverse=True)
sums = np.stack([np.bincount(g, np.nan_to_num(diff[:, b]), len(codes)) for b in range(25)], 1); cnt = np.stack([np.bincount(g, np.isfinite(diff[:, b]), len(codes)) for b in range(25)], 1)
dr = rng.integers(0, len(codes), (1000, len(codes)))
bs = sums[dr].sum(1) / np.maximum(cnt[dr].sum(1), 1)
excess = dict(event_mean=np.nanmean(D.loc[ev_idx, XB].to_numpy(float), 0).tolist(), control_mean=np.nanmean(C.to_numpy(float), 0).tolist(),
              difference=np.nanmean(diff, 0).tolist(), ci95=[np.percentile(bs, 2.5, 0).tolist(), np.percentile(bs, 97.5, 0).tolist()])

# band hiding on the real events
models = load_models(a.runs, a.device, a.n_models)
E = D[D.evidence > .5]; Ws = []
for gr in iter_recorders(a.data, stations=set(E.station)):
    e = E[(E.station == gr['station']) & (E.recorder == gr['recorder'])]
    if e.empty: continue
    keep = window_keep(gr['X'], gr['bad']); ts = gr['t0'] + pd.to_timedelta(keep, unit='min')
    pos = pd.Series(np.arange(len(ts)), index=ts).loc[e.t_start].to_numpy()
    Ws.append(blank_above_nyquist(stack(gr['X'], keep[pos]), gr['recorder']))
W = np.concatenate(Ws); s0, p0 = (x.mean(0) for x in run_models(models, W, a.device))
dev, dsh = [], []
for b in range(25):
    Wb = W.copy(); Wb[:, :, b] = np.nan
    s1, p1 = (x.mean(0) for x in run_models(models, Wb, a.device))
    dev.append(float(np.abs(p1 - p0).mean())); dsh.append(float(np.abs(s1 - s0).mean()))
syn = json.load(open('results/heldout_B2.json'))['band_occlusion_mean_abs_change']
out = dict(bands_hz=BANDS, events=int(len(ev_idx)), event_days=int(len(codes)), controls=int(len(P)), band_excess=excess,
           top_excess_bands=[BANDS[i] for i in np.argsort(excess['difference'])[::-1][:3]],
           occlusion_real_events=dict(n_models=a.n_models, windows=int(len(W)), evidence_mean_abs_change=dev, share_mean_abs_change=dsh,
                                      top_bands_evidence=[BANDS[i] for i in np.argsort(dev)[::-1][:3]], top_bands_share=[BANDS[i] for i in np.argsort(dsh)[::-1][:3]]),
           occlusion_heldout_share_top=[BANDS[i] for i in np.argsort(syn)[::-1][:3]])
json.dump(out, open('results/event_bands.json', 'w'), indent=1)
print('excess diff', np.round(excess['difference'], 2)); print('top excess', out['top_excess_bands'])
print('occl evidence', np.round(dev, 3)); print('occl share', np.round(dsh, 4)); print(out['occlusion_real_events']['top_bands_evidence'], out['occlusion_real_events']['top_bands_share'], out['occlusion_heldout_share_top'])
