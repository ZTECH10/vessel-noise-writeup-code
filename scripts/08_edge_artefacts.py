"""Recording-edge artefact check: are weekday and hour-of-day patterns made by when recorders switch on and off?

Written before running it (CHANGELOG.md, 'Pre-registered expectations'):
  artefact signature : event rates in windows within 1 h (and 24 h) of a recording-segment start or end are clearly higher
                       than in interior windows; after removing windows within 24 h of an edge, the Richards Bay Sunday/Monday
                       excess and the 06:00 peak shrink or vanish (Holm-corrected p >= 0.05).
  otherwise          : effects that survive trimming with Holm-corrected p < 0.05 count as supporting evidence only.
Method:
  (a) continuous recording segments per station and recorder from the raw minute records, split at gaps > 1 h;
  (b) event rates (evidence > 0.5, per 24 h of observed minutes) untrimmed, without windows within 1 h of an edge, and
      without windows within 24 h of an edge; edge vs interior rates;
  (c) per recorder with >= 8 weeks of days left, the weekly test (chi-square of weekday events against weekday observed
      minutes; null: weekday labels shuffled among the days of the same week) and the hour-of-day test (chi-square of hourly
      events against hourly observed minutes; null: hours shuffled among the windows of the same day), untrimmed and trimmed;
  (d) Holm correction across the recorders tested, separately for each test and each version.

Usage: python scripts/08_edge_artefacts.py --data $SA [--windows results/real_windows_G3.parquet] [--n_perm 1000]
Output: results/edge_artefacts.json
"""
import argparse, glob, json, os
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--data', required=True); ap.add_argument('--windows', default='results/real_windows_G3.parquet')
ap.add_argument('--n_perm', type=int, default=1000); ap.add_argument('--min_days', type=int, default=56)
a = ap.parse_args()
rng = np.random.default_rng(0)
DAYS = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']

# (a) segments from raw records
seg = []
for f in sorted(glob.glob(a.data.rstrip('/') + '/acoustics/*.parquet')):
    st = os.path.basename(f)[:-8]
    d = pd.read_parquet(f, columns=['recorder', 't'])
    for rec, g in d.groupby('recorder'):
        t = np.sort(g.t.dt.floor('min').unique())
        brk = np.nonzero(np.diff(t) > np.timedelta64(60, 'm'))[0]
        starts = np.r_[t[0], t[brk + 1]]; ends = np.r_[t[brk], t[-1]]
        seg += [dict(station=st, recorder=rec, start=s, end=e) for s, e in zip(starts, ends)]
SEG = pd.DataFrame(seg)

D = pd.read_parquet(a.windows)
D['ev'] = D.evidence > .5; D['t_end'] = D.t_start + pd.Timedelta(minutes=15)
D['edge_min'] = np.inf
for (st, rec), g in SEG.groupby(['station', 'recorder']):
    k = (D.station == st) & (D.recorder == rec)
    if not k.any(): continue
    ts, te = D.loc[k, 't_start'].to_numpy(), D.loc[k, 't_end'].to_numpy()
    s, e = g.start.to_numpy(), g.end.to_numpy()
    i = np.searchsorted(s, ts, side='right') - 1                    # segment holding each window
    i = np.clip(i, 0, len(s) - 1)
    dist = np.minimum((ts - s[i]) / np.timedelta64(1, 'm'), (e[i] - te) / np.timedelta64(1, 'm') + 1)
    D.loc[k, 'edge_min'] = np.maximum(dist, 0)
D['edge1'] = D.edge_min < 60; D['edge24'] = D.edge_min < 1440
rate = lambda g: float(g.ev.sum() / g.n_obs.sum() * 1440) if g.n_obs.sum() else float('nan')

out = dict(segments=int(len(SEG)), windows=int(len(D)), windows_within_1h=int(D.edge1.sum()), windows_within_24h=int(D.edge24.sum()))
out['rates'] = dict(all=rate(D), edge_1h=rate(D[D.edge1]), interior_1h=rate(D[~D.edge1]), edge_24h=rate(D[D.edge24]), interior_24h=rate(D[~D.edge24]))
out['stations'] = {st: dict(untrimmed=rate(g), trim_1h=rate(g[~g.edge1]), trim_24h=rate(g[~g.edge24]), edge_24h=rate(g[g.edge24]),
                            events=int(g.ev.sum()), events_trim_24h=int(g[~g.edge24].ev.sum()), windows_trim_24h=int((~g.edge24).sum()))
                   for st, g in D.groupby('station')}


def chi(e, m, lab, k):
    E = np.bincount(lab, e, k); M = np.bincount(lab, m, k); exp = e.sum() * M / M.sum(); ok = exp > 0
    return float((((E - exp) ** 2)[ok] / exp[ok]).sum())


def weekly(g):
    d = g.assign(date=g.t_start.dt.normalize()).groupby('date').agg(e=('ev', 'sum'), m=('n_obs', 'sum')).reset_index()
    if len(d) < a.min_days: return None
    wd = d.date.dt.day_of_week.to_numpy(); e, m = d.e.to_numpy(float), d.m.to_numpy(float)
    wk = (d.date - pd.to_timedelta(wd, unit='D')).to_numpy(); groups = [np.nonzero(wk == w)[0] for w in np.unique(wk)]
    obs = chi(e, m, wd, 7); null = []
    for _ in range(a.n_perm):
        p = wd.copy()
        for gi in groups: p[gi] = wd[rng.permutation(gi)]
        null.append(chi(e, m, p, 7))
    r = np.bincount(wd, e, 7) / np.maximum(np.bincount(wd, m, 7), 1) * 1440
    return dict(days=len(d), p=float((1 + (np.array(null) >= obs).sum()) / (1 + a.n_perm)), rate=dict(zip(DAYS, np.round(r, 3).tolist())),
                days_by_weekday=dict(zip(DAYS, np.bincount(wd, minlength=7).tolist())))


def hourly(g):
    if g.t_start.dt.normalize().nunique() < a.min_days: return None
    hr = g.t_start.dt.hour.to_numpy(); e, m = g.ev.to_numpy(float), g.n_obs.to_numpy(float)
    day = g.t_start.dt.normalize().to_numpy(); groups = [np.nonzero(day == x)[0] for x in np.unique(day)]
    groups = [gi for gi in groups if len(gi) > 1]
    obs = chi(e, m, hr, 24); null = []
    for _ in range(a.n_perm):
        p = hr.copy()
        for gi in groups: p[gi] = hr[rng.permutation(gi)]
        null.append(chi(e, m, p, 24))
    r = np.bincount(hr, e, 24) / np.maximum(np.bincount(hr, m, 24), 1) * 1440
    return dict(p=float((1 + (np.array(null) >= obs).sum()) / (1 + a.n_perm)), peak_hour=int(np.argmax(r)), rate_06=float(r[6]),
                rate_median_hour=float(np.median(r)))


def holm(ps):
    keys = [k for k, v in ps.items() if v is not None]; order = sorted(keys, key=lambda k: ps[k]); n = len(order); adj, run = {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (n - i) * ps[k])); adj[k] = run
    return adj


out['tests'] = {}
for version, sel in (('untrimmed', D), ('trim_24h', D[~D.edge24])):
    res = {}
    for (st, rec), g in sel.groupby(['station', 'recorder']):
        w, h = weekly(g), hourly(g)
        if w or h: res[f'{st} | {rec}'] = dict(weekly=w, hourly=h)
    for test in ('weekly', 'hourly'):
        adj = holm({k: (v[test]['p'] if v[test] else None) for k, v in res.items()})
        for k, p in adj.items(): res[k][test]['p_holm'] = p
    out['tests'][version] = res
# pooled hour-of-day share of windows at 06:00 among stations with >= 30 days, untrimmed vs trimmed
big = D.groupby('station').t_start.apply(lambda s: s.dt.normalize().nunique()); big = big[big >= 30].index
for version, sel in (('untrimmed', D), ('trim_24h', D[~D.edge24])):
    s = sel[sel.station.isin(big)]; H = s.groupby(s.t_start.dt.hour).ev.mean() * 100
    out.setdefault('hour_pct', {})[version] = dict(peak_hour=int(H.idxmax()), peak_pct=float(H.max()), pct_06=float(H.get(6, np.nan)),
                                                   median_pct=float(H.median()))
json.dump(out, open('results/edge_artefacts.json', 'w'), indent=1, default=str)
print({k: v for k, v in out.items() if k not in ('stations', 'tests')})
for st, r in out['stations'].items(): print(f"{st:20s}", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
for version, res in out['tests'].items():
    print('==', version)
    for k, v in res.items():
        w, h = v['weekly'], v['hourly']
        print(f"{k[:60]:60s} weekly p={w['p']:.3f} holm={w['p_holm']:.3f} {w['rate']}" if w else f"{k[:60]:60s} weekly -",
              f"| hourly p={h['p']:.3f} holm={h['p_holm']:.3f} peak {h['peak_hour']:02d}h r06={h['rate_06']:.2f} med={h['rate_median_hour']:.2f}" if h else '| hourly -')
