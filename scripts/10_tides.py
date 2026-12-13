"""R2 Tides / flow noise. Does the hourly event rate, the model-free proxy rate or the 31.6 Hz level follow the lunar semidiurnal
tide (M2, 12.42 h), the solar semidiurnal (S2, 12.00 h), the day (24 h) or the week (7 d)?

Pre-registered (CHANGELOG.md, R2). Per recorder with >= 30 days of data. Statistic: amplitude of a weighted harmonic regression
at the period (weights = observed minutes per hour). Amplitudes do not depend on the unknown clock offset (a shift changes only
the phase). Within-day tests use each day's anomalies (the day's weighted mean removed).
Nulls (>= 999 draws): M2 — whole days shuffled (each day keeps its solar 24 h / 12 h shape; the lunar phase progression is
scrambled); 24 h and S2 — hours shuffled within each day; 7 d — on daily means, days shuffled within each calendar week.
A circular shift by whole days (the brief's suggestion) leaves the amplitude of a near-continuous series unchanged, so we did
not use it. Holm across recorders for each series and period.
Usage: python scripts/10_tides.py [--n_perm 999]
Output: results/tides.json
"""
import argparse, json
import numpy as np, pandas as pd

ap = argparse.ArgumentParser(); ap.add_argument('--n_perm', type=int, default=999); ap.add_argument('--min_days', type=int, default=30)
a = ap.parse_args()
rng = np.random.default_rng(0)
D = pd.read_parquet('results/real_windows_G3.parquet')
F = pd.read_parquet('results/window_features.parquet', columns=['station', 'recorder', 't_start', 'proxy'])
D = D.merge(F, on=['station', 'recorder', 't_start'])
D['ev'] = (D.evidence > .5).astype(float); D['hour'] = D.t_start.dt.floor('h')
H316 = pd.read_parquet('results/hourly_316.parquet')


def amp_batch(Y, Wt, T, P):
    """Weighted harmonic amplitude for each row of Y (draws x n) at period P (same units as T)."""
    c, s = np.cos(2 * np.pi * T / P), np.sin(2 * np.pi * T / P)
    X = np.stack([np.ones_like(c), c, s])                                       # 3 x n
    A = np.einsum('in,dn,jn->dij', X, Wt, X)                                    # d x 3 x 3
    b = np.einsum('in,dn->di', X, Wt * Y)
    beta = np.linalg.solve(A + 1e-12 * np.eye(3), b[..., None])[..., 0]
    return np.hypot(beta[:, 1], beta[:, 2])


def daymat(h, col, wcol):
    """Day x 24 matrices of value and weight; day index; anomaly within day."""
    h = h.copy(); h['day'] = h.hour.dt.normalize(); h['hh'] = h.hour.dt.hour
    days = np.sort(h.day.unique()); di = np.searchsorted(days, h.day.to_numpy())
    Y = np.zeros((len(days), 24)); Wt = np.zeros((len(days), 24))
    Y[di, h.hh.to_numpy()] = h[col].to_numpy(); Wt[di, h.hh.to_numpy()] = h[wcol].to_numpy()
    dm = (Y * Wt).sum(1) / np.maximum(Wt.sum(1), 1e-30)
    return days, Y - dm[:, None] * (Wt > 0), Wt, dm


def test_series(h, col, wcol):
    days, Y, Wt, dm = daymat(h, col, wcol)
    t_hours = ((days - days[0]) / np.timedelta64(1, 'h')).astype(float)[:, None] + np.arange(24)[None, :]
    T = t_hours.ravel(); y = Y.ravel(); w = Wt.ravel(); res = {}
    for name, P in (('M2_12.42h', 12.4206), ('S2_12h', 12.0), ('24h', 24.0)):
        obs = amp_batch(y[None], w[None], T, P)[0]; null = []
        for _ in range((a.n_perm + 99) // 100):
            n = min(100, a.n_perm - len(null))
            if name.startswith('M2'):
                idx = np.stack([rng.permutation(len(days)) for _ in range(n)])
                Yp, Wp = Y[idx].reshape(n, -1), Wt[idx].reshape(n, -1)
            else:
                idx = np.argsort(rng.random((n, len(days), 24)), axis=2)
                Yp = np.take_along_axis(np.broadcast_to(Y, (n,) + Y.shape), idx, 2).reshape(n, -1)
                Wp = np.take_along_axis(np.broadcast_to(Wt, (n,) + Wt.shape), idx, 2).reshape(n, -1)
            null += amp_batch(Yp, Wp, T, P).tolist()
        null = np.array(null)
        res[name] = dict(amplitude=float(obs), null_median=float(np.median(null)), p=float((1 + (null >= obs).sum()) / (1 + len(null))))
    # weekly on daily means
    dw = Wt.sum(1); keep = dw > 0
    td = ((days - days[0]) / np.timedelta64(1, 'D')).astype(float)[keep]; yd, wd = dm[keep], dw[keep]
    wk = pd.DatetimeIndex(days[keep]).to_period('W').astype(str).to_numpy(); groups = [np.nonzero(wk == x)[0] for x in np.unique(wk)]
    obs = amp_batch(yd[None], wd[None], td, 7.0)[0]; null = []
    for _ in range(a.n_perm):
        p = np.arange(len(yd))
        for g in groups: p[g] = g[rng.permutation(len(g))]
        null.append(amp_batch(yd[p][None], wd[p][None], td, 7.0)[0])
    null = np.array(null)
    res['7d'] = dict(amplitude=float(obs), null_median=float(np.median(null)), p=float((1 + (null >= obs).sum()) / (1 + len(null))))
    return dict(days=int(len(days)), mean=float((dm * dw).sum() / dw.sum()), **res)


out = dict(n_perm=a.n_perm, recorders={})
for (st, rec), g in D.groupby(['station', 'recorder']):
    if g.t_start.dt.normalize().nunique() < a.min_days: continue
    h = g.groupby('hour').agg(ev=('ev', 'sum'), px=('proxy', 'sum'), m=('n_obs', 'sum')).reset_index()
    h['ev_rate'] = h.ev / h.m * 60; h['px_rate'] = h.px / h.m * 60          # per observed hour
    r = dict(events=int(g.ev.sum()))
    r['events_per_obs_hour'] = test_series(h, 'ev_rate', 'm')
    r['proxy_per_obs_hour'] = test_series(h, 'px_rate', 'm')
    l = H316[(H316.station == st) & (H316.recorder == rec)]
    r['level_31.6Hz_dB'] = test_series(l, 'level_316', 'minutes')
    out['recorders'][f'{st} | {rec}'] = r
    print(st, rec[:28], {s: {k: round(v['p'], 3) for k, v in r[s].items() if isinstance(v, dict)} for s in ('events_per_obs_hour', 'proxy_per_obs_hour', 'level_31.6Hz_dB')}, flush=True)


def holm(ps):
    o = sorted(ps, key=ps.get); n = len(o); adj, run = {}, 0.0
    for i, k in enumerate(o):
        run = max(run, min(1.0, (n - i) * ps[k])); adj[k] = run
    return adj


for s in ('events_per_obs_hour', 'proxy_per_obs_hour', 'level_31.6Hz_dB'):
    for per in ('M2_12.42h', 'S2_12h', '24h', '7d'):
        adj = holm({k: v[s][per]['p'] for k, v in out['recorders'].items()})
        for k, p in adj.items(): out['recorders'][k][s][per]['p_holm'] = p
out['summary'] = {s: {per: [k for k, v in out['recorders'].items() if v[s][per]['p_holm'] < .05] for per in ('M2_12.42h', 'S2_12h', '24h', '7d')}
                  for s in ('events_per_obs_hour', 'proxy_per_obs_hour', 'level_31.6Hz_dB')}
json.dump(out, open('results/tides.json', 'w'), indent=1)
print(json.dumps(out['summary'], indent=1))
for k, v in out['recorders'].items():
    m = v['level_31.6Hz_dB']['M2_12.42h']; e = v['events_per_obs_hour']['M2_12.42h']
    print(f"{k[:55]:55s} 31.6Hz M2 amp {m['amplitude']:.2f} dB (null {m['null_median']:.2f}) holm {m['p_holm']:.3f} | events M2 holm {e['p_holm']:.3f}")
