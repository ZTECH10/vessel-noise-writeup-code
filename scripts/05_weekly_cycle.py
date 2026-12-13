"""Weekly-cycle test: do passage-like events follow the working week, as ship traffic does and natural sound does not?

Written before looking at the outcome (CHANGELOG.md, 'Pre-registered expectations'):
  signature : at stations with >= 8 weeks of data, the event rate per observed minute differs by weekday (most likely lower
              on Sunday at the busiest stations), pooled permutation p < 0.05, while the control (daily received level)
              shows no comparable weekly cycle.
  null      : weekday event rates indistinguishable from uniform (pooled p >= 0.05), or the level control cycles as
              strongly (then a cycle is not specific to ship-like sound).
Method: events = windows with evidence > 0.5 (also 0.9). Per station, observed minutes and events are summed per recording
day. Statistic = chi-square of weekday event counts against the counts expected from each weekday's observed minutes.
Control statistic = spread (F ratio) of the daily mean window level across weekdays. Null distribution: whole days keep
their events, minutes and level, and the weekday labels of the days are shuffled within station (safe for repeated
observations inside a day). Pooled statistic = sum over stations, using the same shuffles.
Second null (added after the first run, because the level control came out at p ~ 1 at most stations: slow seasonal drift
makes a free shuffle of days conservative): weekday labels are shuffled only among the days of the same calendar week,
which keeps the seasonal structure. Both are reported. The export clock's timezone is
unverified, so weekday boundaries may be shifted by a few hours.

Usage: python scripts/05_weekly_cycle.py [--windows results/real_windows_G3.parquet] [--n_perm 2000]
Output: results/weekly_cycle.json
"""
import argparse, json
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--windows', default='results/real_windows_G3.parquet'); ap.add_argument('--n_perm', type=int, default=2000)
ap.add_argument('--min_days', type=int, default=56)
a = ap.parse_args()
rng = np.random.default_rng(0)
DAYS = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
D = pd.read_parquet(a.windows)
D['date'] = D.t_start.dt.normalize()
D['ev5'] = D.evidence > .5; D['ev9'] = D.evidence > .9


def chi(e, m, wd):
    E = np.bincount(wd, e, 7); M = np.bincount(wd, m, 7)
    exp = e.sum() * M / M.sum()
    k = exp > 0
    return float((((E - exp) ** 2)[k] / exp[k]).sum())


def fstat(lv, wd):
    g = np.bincount(wd, minlength=7); k = g > 0
    mu = np.bincount(wd, lv, 7)[k] / g[k]; grand = lv.mean()
    between = (g[k] * (mu - grand) ** 2).sum() / (k.sum() - 1)
    within = ((lv - (np.bincount(wd, lv, 7) / np.maximum(g, 1))[wd]) ** 2).sum() / (len(lv) - k.sum())
    return float(between / within)


out = {'stations': {}, 'n_perm': a.n_perm, 'min_days': a.min_days}
pooled_obs = {'ev5': 0.0, 'ev9': 0.0, 'level': 0.0}; pooled_null = {}
for st, g in D.groupby('station'):
    d = g.groupby('date').agg(ev5=('ev5', 'sum'), ev9=('ev9', 'sum'), m=('n_obs', 'sum'), level=('level_db', 'mean')).reset_index()
    if len(d) < a.min_days: continue
    wd = d.date.dt.day_of_week.to_numpy(); m = d.m.to_numpy(float)
    res = dict(days=len(d), weekday_days=np.bincount(wd, minlength=7).tolist())
    wk = (d.date - pd.to_timedelta(wd, unit='D')).to_numpy()          # Monday of each day's week
    groups = [np.nonzero(wk == w)[0] for w in np.unique(wk)]
    def within_week():
        p = wd.copy()
        for gi in groups: p[gi] = wd[rng.permutation(gi)]
        return p
    perm_sets = {'free': [rng.permutation(wd) for _ in range(a.n_perm)], 'within_week': [within_week() for _ in range(a.n_perm)]}
    for key in ('ev5', 'ev9', 'level'):
        x = d[key].to_numpy(float)
        f = (lambda w: fstat(x, w)) if key == 'level' else (lambda w: chi(x, m, w))
        obs = f(wd); r = dict(stat=obs)
        for nm, perms in perm_sets.items():
            null = np.array([f(p) for p in perms])
            pooled_null[(key, nm)] = pooled_null.get((key, nm), 0) + null
            r[f'p_{nm}'] = float((1 + (null >= obs).sum()) / (1 + a.n_perm))
        pooled_obs[key] += obs
        if key == 'level':
            r['by_weekday_db'] = dict(zip(DAYS, np.round(np.bincount(wd, x, 7) / np.maximum(np.bincount(wd, minlength=7), 1), 2).tolist()))
        else:
            r['events'] = int(x.sum())
            r['rate_per_24h_obs'] = dict(zip(DAYS, np.round(np.bincount(wd, x, 7) / np.maximum(np.bincount(wd, m, 7), 1) * 1440, 3).tolist()))
        res[key] = r
    out['stations'][st] = res
out['pooled'] = {k: dict(stat=pooled_obs[k], **{f'p_{nm}': float((1 + (pooled_null[(k, nm)] >= pooled_obs[k]).sum()) / (1 + a.n_perm)) for nm in ('free', 'within_week')}) for k in pooled_obs}
# pooled weekday profile (rate per observed minute over the tested stations)
T = D[D.station.isin(out['stations'])]
dd = T.groupby(['station', 'date']).agg(ev5=('ev5', 'sum'), m=('n_obs', 'sum')).reset_index(); wd = dd.date.dt.day_of_week.to_numpy()
out['pooled']['rate_per_24h_obs'] = dict(zip(DAYS, np.round(np.bincount(wd, dd.ev5, 7) / np.bincount(wd, dd.m, 7) * 1440, 3).tolist()))
json.dump(out, open('results/weekly_cycle.json', 'w'), indent=1)
for st, r in out['stations'].items():
    print(f"{st:20s} days {r['days']:4d} | ev>0.5 n={r['ev5']['events']:3d} p={r['ev5']['p_free']:.3f}/{r['ev5']['p_within_week']:.3f} | ev>0.9 p={r['ev9']['p_free']:.3f}/{r['ev9']['p_within_week']:.3f} | level p={r['level']['p_free']:.3f}/{r['level']['p_within_week']:.3f}")
    print('   rate', r['ev5']['rate_per_24h_obs'], '\n   level', r['level']['by_weekday_db'])
print('pooled', json.dumps(out['pooled']))
