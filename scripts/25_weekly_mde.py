"""Minimum detectable effect of the weekly-cycle test (scripts/05_weekly_cycle.py). We simulate events with each station's real
daily observed minutes and weekdays and its overall event rate, with the weekend (Saturday and Sunday) rate lowered by a fraction d,
and find the d that the pooled test (sum of per-station chi-square statistics, 5% level, critical value from simulations with
d = 0) detects with 80% power. Also for Richards Bay alone. Usage: python scripts/25_weekly_mde.py   Output: results/weekly_mde.json
"""
import json
import numpy as np, pandas as pd

rng = np.random.default_rng(0); NS = 2000
D = pd.read_parquet('results/real_windows_G3.parquet'); D['ev'] = D.evidence > .5; D['date'] = D.t_start.dt.normalize()
st = []
for s, g in D.groupby('station'):
    d = g.groupby('date').agg(e=('ev', 'sum'), m=('n_obs', 'sum')).reset_index()
    if len(d) >= 56: st.append((s, d.date.dt.day_of_week.to_numpy(), d.m.to_numpy(float), g.ev.sum() / g.n_obs.sum()))


def chi(e, m, wd):
    E = np.bincount(wd, e, 7); M = np.bincount(wd, m, 7); exp = e.sum() * M / M.sum(); k = exp > 0
    return (((E - exp) ** 2)[k] / exp[k]).sum()


def stats(d, which):
    out = np.zeros(NS)
    for s, wd, m, r in which:
        lam = r * m * np.where(wd >= 5, 1 - d, 1.0)
        for i in range(NS): out[i] += chi(rng.poisson(lam).astype(float), m, wd)
    return out


res = {}
for name, which in (('pooled', st), ('Richards Bay', [x for x in st if x[0].startswith('01')])):
    crit = np.percentile(stats(0.0, which), 95); curve = {}
    for d in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
        curve[d] = float((stats(d, which) > crit).mean())
    mde = next((d for d, p in curve.items() if p >= .8), None)
    res[name] = dict(stations=[x[0] for x in which], events=int(sum(x[3] * x[2].sum() for x in which)), power_by_weekend_drop=curve,
                     weekend_drop_detectable_80pct=mde)
    print(name, curve, mde)
json.dump(res, open('results/weekly_mde.json', 'w'), indent=1)
