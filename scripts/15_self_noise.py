"""R7 Recorder self-noise. Some units show hourly spike minutes 25–40 dB above their surroundings. If events come from such spikes,
the loudest minute of event windows will cluster at fixed minutes of the hour, and masking isolated spike minutes will remove
events.

Pre-registered (CHANGELOG.md, R7): per recorder with >= 10 events, the minute-of-hour distribution of event windows' loudest
minute is compared with that of all its windows (chi-square; null: the same number of windows drawn at random from the recorder,
999 draws; Holm across recorders). Isolated spike minutes (> 20 dB above the window's median broadband level, neighbours not) are
masked and those windows rerun with all 8 models. Holm p < .05 or >= 25% of a recorder's events removed → part of that recorder's
events is self-noise.
Usage: python scripts/15_self_noise.py --data $SA --runs <8 run dirs>      Output: results/self_noise.json
"""
import argparse, json, os, sys
import numpy as np, pandas as pd, torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from wu.realwin import iter_recorders, window_keep, stack, broadband, blank_above_nyquist, load_models, run_models

torch.set_num_threads(int(os.environ.get('NT', 2)))
ap = argparse.ArgumentParser()
ap.add_argument('--data', required=True); ap.add_argument('--runs', nargs='+', required=True); ap.add_argument('--n_perm', type=int, default=999)
ap.add_argument('--device', default='mps' if torch.backends.mps.is_available() else 'cpu')
a = ap.parse_args()
rng = np.random.default_rng(0)
D = pd.read_parquet('results/real_windows_G3.parquet')
F = pd.read_parquet('results/window_features.parquet', columns=['station', 'recorder', 't_start', 'loud_moh', 'spike'])
D = D.merge(F, on=['station', 'recorder', 't_start']); D['ev'] = D.evidence > .5


def chi(counts, p):
    e = counts.sum() * p; k = e > 0
    return float(((counts - e) ** 2 / np.where(k, e, 1))[k].sum())


out = dict(recorders={})
for (st, rec), g in D.groupby(['station', 'recorder']):
    if g.ev.sum() < 10: continue
    allc = np.bincount(g.loud_moh, minlength=60).astype(float); p = allc / allc.sum()
    evc = np.bincount(g.loud_moh[g.ev], minlength=60).astype(float); n = int(evc.sum())
    obs = chi(evc, p)
    null = [chi(np.bincount(rng.choice(g.loud_moh.to_numpy(), n, replace=False), minlength=60).astype(float), p) for _ in range(a.n_perm)]
    top = np.argsort(evc)[::-1][:3]
    out['recorders'][f'{st} | {rec}'] = dict(events=n, p=float((1 + (np.array(null) >= obs).sum()) / (1 + a.n_perm)),
                                            top_minutes=[dict(minute=int(m), events=int(evc[m]), expected=float(n * p[m])) for m in top],
                                            event_windows_with_spike=int((g.ev & g.spike).sum()), windows_with_spike=int(g.spike.sum()), windows=int(len(g)))
o = sorted(out['recorders'], key=lambda k: out['recorders'][k]['p']); run = 0.0
for i, k in enumerate(o):
    run = max(run, min(1.0, (len(o) - i) * out['recorders'][k]['p'])); out['recorders'][k]['p_holm'] = run

# masking isolated spike minutes, rerun with 8 models
models = load_models(a.runs, a.device)
D['evidence_masked'] = D.evidence
for gr in iter_recorders(a.data):
    keep = window_keep(gr['X'], gr['bad']); ts = gr['t0'] + pd.to_timedelta(keep, unit='min')
    W = blank_above_nyquist(stack(gr['X'], keep), gr['recorder'])
    L = broadband(W); med = np.nanmedian(L, 1, keepdims=True)
    up = np.nan_to_num(L - med, nan=-99) > 20
    nb = np.zeros_like(up); nb[:, 1:] |= up[:, :-1]; nb[:, :-1] |= up[:, 1:]
    sp = up & ~nb; hit = sp.any(1)
    if not hit.any(): continue
    Wm = W[hit].copy(); Wm[sp[hit]] = np.nan
    _, P = run_models(models, Wm, a.device)
    k = (D.station == gr['station']) & (D.recorder == gr['recorder'])
    pos = pd.Series(np.arange(len(ts)), index=ts)
    sub = D.index[k][D.loc[k, 't_start'].isin(ts[hit])]
    D.loc[sub, 'evidence_masked'] = pd.Series(P.mean(0), index=ts[hit]).loc[D.loc[sub, 't_start']].to_numpy()
    print(gr['station'], gr['recorder'][:28], 'spike windows', int(hit.sum()), flush=True)
D['ev_m'] = D.evidence_masked > .5
for (st, rec), g in D.groupby(['station', 'recorder']):
    key = f'{st} | {rec}'; r = out['recorders'].setdefault(key, dict(events=int(g.ev.sum())))
    r.update(events_masked=int(g.ev_m.sum()), events_removed=int((g.ev & ~g.ev_m).sum()), events_added=int((~g.ev & g.ev_m).sum()),
             fraction_removed=float((g.ev & ~g.ev_m).sum() / max(g.ev.sum(), 1)),
             rate_per_24h_obs=float(g.ev.sum() / g.n_obs.sum() * 1440), rate_masked_per_24h_obs=float(g.ev_m.sum() / g.n_obs.sum() * 1440))
out['all'] = dict(events=int(D.ev.sum()), events_masked=int(D.ev_m.sum()), removed=int((D.ev & ~D.ev_m).sum()), added=int((~D.ev & D.ev_m).sum()),
                  event_windows_with_spike=int((D.ev & D.spike).sum()), windows_with_spike=int(D.spike.sum()))
out['flagged'] = [k for k, v in out['recorders'].items() if v.get('p_holm', 1) < .05 or v.get('fraction_removed', 0) >= .25]
json.dump(out, open('results/self_noise.json', 'w'), indent=1)
for k, v in out['recorders'].items(): print(k[:55], {x: (round(y, 3) if isinstance(y, float) else y) for x, y in v.items() if x != 'top_minutes'}, v.get('top_minutes', '')[:2] if v.get('top_minutes') else '')
print(out['all'], out['flagged'])
