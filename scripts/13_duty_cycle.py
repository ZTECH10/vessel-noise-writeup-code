"""R5 Duty-cycle emulation. Some recorders observe only part of each hour (St Francis 5 on / 15 off in 2017–18 and 15 on / 45 off
in 2015; Cape Recife and Riy Banks 13 on / 47 off; Fish Hoek 5 on / 5 off). On units that record continuously we blank minutes to
reproduce each schedule, rebuild the windows with the same rule as inference, and rerun the model-free proxy and 2 of the 8 models
(full and masked use the same 2 models), to measure what the schedule alone does to the rates.

Pre-registered (CHANGELOG.md, R5): masked / full rate ratio (per observed minute) outside 0.75–1.33 with a day-bootstrap interval
excluding 1 → comparisons between stations with different schedules are not valid without correction.
Also: runs of event windows (event windows whose starts are <= 60 min apart form one run) per observed day.
Usage: python scripts/13_duty_cycle.py --data $SA --runs <run dirs> [--n_models 2]
Output: results/duty_cycle.json
"""
import argparse, json, os, sys
import numpy as np, pandas as pd, torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from wu.realwin import iter_recorders, window_keep, stack, proxy, load_models, run_models, blank_above_nyquist

torch.set_num_threads(int(os.environ.get('NT', 2)))
ap = argparse.ArgumentParser()
ap.add_argument('--data', required=True); ap.add_argument('--runs', nargs='+', required=True); ap.add_argument('--n_models', type=int, default=2)
ap.add_argument('--device', default='mps' if torch.backends.mps.is_available() else 'cpu'); ap.add_argument('--n_boot', type=int, default=1000)
a = ap.parse_args()
rng = np.random.default_rng(0)
UNITS = {('01_Richards_Bay', '201383949_Richards_Bay_201383949.1.24000'), ('02_Durban', '8230_ST600_8230.1.48000'),
         ('13_Saldhana_Bay', 'ST300_5344_ST5344.1.96000'), ('13_Saldhana_Bay', 'ST500_5350_ST500_5350.1.48000')}
SCHED = {'5on_15off (St Francis 2017-18)': lambda m: m % 20 < 5, '13on_47off (Cape Recife, Riy Banks)': lambda m: m % 60 < 13,
         '15on_45off (St Francis 2015)': lambda m: m % 60 < 15, '5on_5off (Fish Hoek)': lambda m: m % 10 < 5}
models = load_models(a.runs, a.device, a.n_models)


def summarise(ts, nobs, ev, px):
    day = pd.DatetimeIndex(ts).normalize()
    d = pd.DataFrame(dict(day=day, m=nobs, ev=ev, px=px))
    # runs: event windows whose starts are within 60 min of the previous event window
    te = pd.DatetimeIndex(ts)[ev].sort_values()
    mins = ((te - pd.Timestamp('2000-01-01')) / pd.Timedelta(minutes=1)).to_numpy()
    runs_start = np.r_[True, np.diff(mins) > 60] if len(te) else np.zeros(0, bool)
    rd = pd.Series(1, index=te.normalize()[runs_start]).groupby(level=0).sum() if len(te) else pd.Series(dtype=float)
    g = d.groupby('day').agg(m=('m', 'sum'), ev=('ev', 'sum'), px=('px', 'sum'), w=('m', 'size'))
    g['runs'] = rd.reindex(g.index, fill_value=0)
    return g


out = dict(n_models=a.n_models, units={}, pooled={})
pool = {k: [] for k in SCHED}
for gr in iter_recorders(a.data, stations={u[0] for u in UNITS}):
    if (gr['station'], gr['recorder']) not in UNITS: continue
    key = f"{gr['station']} | {gr['recorder']}"
    clock = (gr['t0'] + pd.to_timedelta(np.arange(len(gr['X'])), unit='min')).minute.to_numpy()
    res = {}
    base = None
    for name, f in [('full', None)] + list(SCHED.items()):
        X = gr['X'] if f is None else np.where(f(clock)[:, None], gr['X'], np.nan).astype(np.float32)
        keep = window_keep(X, gr['bad'])
        W = blank_above_nyquist(stack(X, keep), gr['recorder'])
        S, P = run_models(models, W, a.device)
        nobs = np.isfinite(W[:, :, 0]).sum(1); ev = P.mean(0) > .5; px = proxy(W)
        g = summarise(gr['t0'] + pd.to_timedelta(keep, unit='min'), nobs, ev, px)
        r = dict(windows=int(len(W)), median_obs_per_window=float(np.median(nobs)), obs_days=float(g.m.sum() / 1440),
                 events=int(g.ev.sum()), runs=int(g.runs.sum()), proxy=int(g.px.sum()),
                 events_per_24h_obs=float(g.ev.sum() / g.m.sum() * 1440), runs_per_24h_obs=float(g.runs.sum() / g.m.sum() * 1440),
                 proxy_per_24h_obs=float(g.px.sum() / g.m.sum() * 1440), events_per_window=float(g.ev.sum() / g.w.sum()),
                 proxy_per_window=float(g.px.sum() / g.w.sum()))
        if f is None: base = g
        else:
            j = g.join(base, lsuffix='_m', rsuffix='_f', how='inner')
            pool[name].append(j.assign(unit=key))
        res[name] = r
        print(key[:40], name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    out['units'][key] = res


def ratio_ci(j, col):
    """masked/full rate ratio (per observed minute), bootstrap over unit-days"""
    num_m, den_m, num_f, den_f = (j[f'{col}_m'].to_numpy(float), j['m_m'].to_numpy(float), j[f'{col}_f'].to_numpy(float), j['m_f'].to_numpy(float))
    est = (num_m.sum() / den_m.sum()) / (num_f.sum() / den_f.sum())
    i = rng.integers(0, len(j), (a.n_boot, len(j)))
    v = (num_m[i].sum(1) / den_m[i].sum(1)) / np.maximum(num_f[i].sum(1) / den_f[i].sum(1), 1e-30)
    return dict(ratio=float(est), ci95=[float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))])


for name, js in pool.items():
    j = pd.concat(js)
    out['pooled'][name] = {c: ratio_ci(j, c) for c in ('ev', 'px', 'runs')}
    out['pooled'][name]['days'] = int(len(j))
json.dump(out, open('results/duty_cycle.json', 'w'), indent=1)
print(json.dumps(out['pooled'], indent=1))
