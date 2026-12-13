"""Passage-shape test: do passage-like events look like a passage in the measured sound, compared with matched windows?

Written before looking at the outcome (CHANGELOG.md, 'Pre-registered expectations'):
  signature : events show (a) a larger peak-to-edge rise of the broadband level, a more central and more symmetric peak,
              and (b) a broader spectrum than matched controls; a clearly larger share of events shows a single rise-and-fall.
  null      : effect sizes whose 95% interval (bootstrap over event days) includes zero.
  caveat    : the model was trained on passages with this shape, so a positive result shows that the events look like
              passages in the measured data, not that they are ships.
Definitions (fixed in advance), on observed minutes only:
  broadband level L_j = 10 log10 of the summed band energy of minute j;
  peak-to-edge (dB) = max L - mean(L of the first and last observed minute);
  peak centrality = 1 - |peak position - centre| / 7 (1 = peak in the middle minute, 0 = at an edge), positions in minutes;
  symmetry = min(rise, fall) / max(rise, fall), rise = max L - first L, fall = max L - last L (1 = symmetric, 0 = one-sided);
  single rise-and-fall = peak not at the first or last observed minute, rise >= 3 dB and fall >= 3 dB;
  spectral breadth = number of bands whose excess (max over minutes - median over minutes, dB) is within 6 dB of the
                     largest band excess in the window.
Controls: for each event, up to 5 windows from the same station and recorder, same hour of day, other days, evidence < 0.5,
number of observed minutes within +-2. Windows with fewer than 5 observed minutes are skipped.

Usage: python scripts/06_passage_shape.py --data $SA [--windows results/real_windows_G3.parquet] [--n_boot 1000]
Output: results/passage_shape.json
"""
import argparse, glob, json, os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from wu.sa_lib import COLS

ap = argparse.ArgumentParser()
ap.add_argument('--data', required=True); ap.add_argument('--windows', default='results/real_windows_G3.parquet')
ap.add_argument('--n_boot', type=int, default=1000); ap.add_argument('--k', type=int, default=5)
a = ap.parse_args()
rng = np.random.default_rng(0)
D = pd.read_parquet(a.windows).reset_index(drop=True)
D['hour'] = D.t_start.dt.hour; D['date'] = D.t_start.dt.normalize(); D['ev'] = D.evidence > .5
EV = D[D.ev & (D.n_obs >= 5)]
pairs = []                                   # (event index, control index)
for i, r in EV.iterrows():
    c = D[(D.station == r.station) & (D.recorder == r.recorder) & (D.hour == r.hour) & (D.date != r.date) & (D.evidence < .5)
          & ((D.n_obs - r.n_obs).abs() <= 2) & (D.n_obs >= 5)]
    for j in rng.choice(c.index.to_numpy(), min(a.k, len(c)), replace=False): pairs.append((i, j))
P = pd.DataFrame(pairs, columns=['ev', 'ctl'])
need = pd.Index(np.unique(np.concatenate([P.ev.to_numpy(), P.ctl.to_numpy()])))


def grids(idx):
    out = {}
    W = D.loc[idx]
    for f in sorted(glob.glob(a.data.rstrip('/') + '/acoustics/*.parquet')):
        st = os.path.basename(f)[:-8]; w = W[W.station == st]
        if not len(w): continue
        d = pd.read_parquet(f, columns=['recorder', 't'] + COLS)
        d['m'] = d.t.dt.floor('min'); d = d.sort_values('t').drop_duplicates(['recorder', 'm'], keep='first').set_index(['recorder', 'm'])
        for i, r in w.iterrows():
            mins = pd.date_range(r.t_start, periods=15, freq='min')
            out[i] = d.reindex(pd.MultiIndex.from_arrays([[r.recorder] * 15, mins]))[COLS].to_numpy(np.float64)
    return out


G = grids(need)


def metrics(X):
    ok = np.isfinite(X).all(1); x = X[ok]; pos = np.nonzero(ok)[0]
    L = 10 * np.log10((10 ** (x / 10)).sum(1)); k = int(np.argmax(L))
    rise, fall = L[k] - L[0], L[k] - L[-1]
    exc = x.max(0) - np.median(x, 0)
    return dict(peak_to_edge=L[k] - (L[0] + L[-1]) / 2, centrality=1 - abs(pos[k] - 7) / 7,
                symmetry=min(rise, fall) / max(rise, fall) if max(rise, fall) > 0 else 1.0,
                single_rise_fall=float(0 < k < len(L) - 1 and rise >= 3 and fall >= 3),
                breadth=int((exc >= exc.max() - 6).sum()))


M = pd.DataFrame({i: metrics(G[i]) for i in need}).T.astype(float)
E = M.loc[EV.index[EV.index.isin(P.ev)]]
C = P.join(M, on='ctl').groupby('ev').mean(numeric_only=True).drop(columns='ctl')   # mean of each event's controls
C = C.loc[E.index]
day = D.loc[E.index, 'station'] + '|' + D.loc[E.index, 'date'].astype(str)
codes, g = np.unique(day, return_inverse=True)
out = dict(events=int(len(EV)), events_with_controls=int(len(E)), controls=int(len(P)), event_days=int(len(codes)), metrics={})
for col in ['peak_to_edge', 'centrality', 'symmetry', 'single_rise_fall', 'breadth']:
    diff = (E[col] - C[col]).to_numpy()
    s, n = np.bincount(g, diff, len(codes)), np.bincount(g, minlength=len(codes))
    draw = rng.integers(0, len(codes), (a.n_boot, len(codes)))
    bs = s[draw].sum(1) / n[draw].sum(1)
    out['metrics'][col] = dict(events_mean=float(E[col].mean()), controls_mean=float(C[col].mean()), difference=float(diff.mean()),
                               ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
json.dump(out, open('results/passage_shape.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
