"""R3 Metric weighting. The share is linear energy summed over observed cells, so bands that hold most of a window's energy
dominate it. We put each band's mean share of window energy (held-out mixtures and real windows) next to its occlusion change
(scripts/02_heldout_eval.py), and compare the energy fraction below 200 Hz in events vs matched controls.

Pre-registered (CHANGELOG.md, R3): Spearman(energy share, occlusion) >= .6 → the 31.6 Hz dominance is read as consistent with
the metric's energy weighting. Events vs controls: difference in < 200 Hz fraction with a bootstrap over event days.
Usage: python scripts/11_metric_weighting.py [--val work/data/val_B2.npz]
Output: results/metric_weighting.json; results/event_controls.csv (pairs reused by R12)
"""
import argparse, json, os, sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from wu.realwin import match_controls

ap = argparse.ArgumentParser(); ap.add_argument('--val', default='work/data/val_B2.npz'); ap.add_argument('--n_boot', type=int, default=1000)
a = ap.parse_args()
rng = np.random.default_rng(0)
BANDS = ['31.6', '39.8', '50.1', '63.1', '79.4', '100', '125.9', '158.5', '199.5', '251.2', '316.2', '398.1', '501.2', '631', '794.3', '1000',
         '1258.9', '1584.9', '1995.3', '2511.9', '3162.3', '3981.1', '5011.9', '6309.6', '7943.3']
h = json.load(open('results/heldout_B2.json')); occ = np.array(h['band_occlusion_mean_abs_change'])
X = np.load(a.val)['dB'].astype(np.float64)
E = np.where(np.isfinite(X), 10 ** (X / 10), 0.0); eb_ho = (E.sum(1) / np.maximum(E.sum((1, 2)), 1e-30)[:, None]).mean(0)
del X, E
F = pd.read_parquet('results/window_features.parquet')
eb_real = F[[f'e_b{i:02d}' for i in range(25)]].to_numpy().mean(0)
D = pd.read_parquet('results/real_windows_G3.parquet').merge(F[['station', 'recorder', 't_start', 'lf_frac']], on=['station', 'recorder', 't_start'])
P = match_controls(D); P.to_csv('results/event_controls.csv', index=False)
ev = D.loc[P.ev.unique()]
ctl = P.assign(lf=D.loc[P.ctl, 'lf_frac'].to_numpy()).groupby('ev').lf.mean()
diff = ev.lf_frac.loc[ctl.index].to_numpy() - ctl.to_numpy()
day = (ev.station + '|' + ev.t_start.dt.strftime('%Y-%m-%d')).loc[ctl.index].to_numpy()
codes, g = np.unique(day, return_inverse=True); s, n = np.bincount(g, diff), np.bincount(g)
dr = rng.integers(0, len(codes), (a.n_boot, len(codes))); bs = s[dr].sum(1) / n[dr].sum(1)
rho_ho = spearmanr(eb_ho, occ); rho_real = spearmanr(eb_real, occ)
out = dict(bands_hz=BANDS, energy_share_heldout=eb_ho.tolist(), energy_share_real=eb_real.tolist(), occlusion=occ.tolist(),
           energy_below_200Hz_heldout=float(eb_ho[:9].sum()), energy_below_200Hz_real=float(eb_real[:9].sum()),
           top_energy_band_heldout=BANDS[int(np.argmax(eb_ho))], top_occlusion_band=BANDS[int(np.argmax(occ))],
           spearman_energy_occlusion_heldout=dict(rho=float(rho_ho.statistic), p=float(rho_ho.pvalue)),
           spearman_energy_occlusion_real=dict(rho=float(rho_real.statistic), p=float(rho_real.pvalue)),
           events=int(len(ctl)), controls=int(len(P)), event_days=int(len(codes)),
           lf_frac_events=float(ev.lf_frac.loc[ctl.index].mean()), lf_frac_controls=float(ctl.mean()),
           lf_frac_difference=float(diff.mean()), lf_frac_difference_ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
           lf_frac_real_by_station={st: float(v) for st, v in F.groupby('station').lf_frac.median().items()})
json.dump(out, open('results/metric_weighting.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in out.items() if not isinstance(v, list)}, indent=1))
print('energy share held-out', np.round(eb_ho, 3)); print('energy share real', np.round(eb_real, 3)); print('occlusion', np.round(occ, 4))
