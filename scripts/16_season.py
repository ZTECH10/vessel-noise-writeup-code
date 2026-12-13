"""R8 Season (EXPLORATORY; no pre-registered decision). Monthly event and model-free proxy rates per station with coverage, with
months of known biological sound marked:
  humpback whales: east coast (Richards Bay, Durban) Jun–Nov (IUCN-MMPATF IMMA factsheet, FINDINGS #34); south coast / Algoa Bay
  (St Francis, Cape Recife, Riy Banks, St Croix, Bird Island) mid-Jun–mid-Dec, counted Jun–Dec (Schoeman et al. 2022, FINDINGS #31);
  west coast (Saldanha Bay, Sea Point, Fish Hoek) Oct–Nov (Findlay et al. 2017, FINDINGS #34);
  fish choruses: Oct–Mar, reported for St Francis / Algoa Bay (Schoeman et al. 2022), so marked for the south-coast stations only.
Rate ratio (marked months / other months, events per observed hour) with a bootstrap over recording days.
Usage: python scripts/16_season.py      Output: results/season.json
"""
import json, os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from wu.realwin import day_boot_ratio

rng = np.random.default_rng(0)
D = pd.read_parquet('results/real_windows_G3.parquet')
F = pd.read_parquet('results/window_features.parquet', columns=['station', 'recorder', 't_start', 'proxy'])
D = D.merge(F, on=['station', 'recorder', 't_start']); D['ev'] = D.evidence > .5
D['day'] = D.station + '|' + D.recorder + '|' + D.t_start.dt.strftime('%Y-%m-%d'); D['mo'] = D.t_start.dt.month
EAST, SOUTH, WEST = {'01_Richards_Bay', '02_Durban'}, {'07_St_Francis', '03_Cape_Recife', '06_Riy_Banks', '05_St_Croix_Island', '04_Bird_Island'}, \
    {'13_Saldhana_Bay', '10_Sea_Point', '09_Fish_Hoek'}
HUMP = {**{s: {6, 7, 8, 9, 10, 11} for s in EAST}, **{s: {6, 7, 8, 9, 10, 11, 12} for s in SOUTH}, **{s: {10, 11} for s in WEST}}
FISH = {s: {10, 11, 12, 1, 2, 3} for s in SOUTH}


def ratio(g, months, col):
    a, b = g[g.mo.isin(months)], g[~g.mo.isin(months)]
    if a.empty or b.empty or b[col].sum() == 0: return None
    da = a.groupby('day').agg(e=(col, 'sum'), m=('n_obs', 'sum')); db = b.groupby('day').agg(e=(col, 'sum'), m=('n_obs', 'sum'))
    if len(da) < 5 or len(db) < 5: return dict(ratio=float((da.e.sum() / da.m.sum()) / (db.e.sum() / db.m.sum())), ci95=None, days=[len(da), len(db)])
    ia, ib = rng.integers(0, len(da), (1000, len(da))), rng.integers(0, len(db), (1000, len(db)))
    den = db.e.to_numpy()[ib].sum(1) / db.m.to_numpy()[ib].sum(1)
    v = np.where(den > 0, (da.e.to_numpy()[ia].sum(1) / da.m.to_numpy()[ia].sum(1)) / np.where(den > 0, den, 1), np.inf)
    hi = np.percentile(v, 97.5)
    return dict(ratio=float((da.e.sum() / da.m.sum()) / (db.e.sum() / db.m.sum())),
                ci95=[float(np.percentile(v, 2.5)), float(hi) if np.isfinite(hi) else None],   # None: unbounded
                days=[int(len(da)), int(len(db))], events=[int(da.e.sum()), int(db.e.sum())])


out = dict(label='exploratory', stations={})
for st, g in D.groupby('station'):
    m = g.groupby('mo').agg(days=('day', 'nunique'), obs_hours=('n_obs', lambda x: x.sum() / 60), events=('ev', 'sum'), proxy=('proxy', 'sum'))
    m['events_per_obs_hour'] = m.events / m.obs_hours; m['proxy_per_obs_hour'] = m.proxy / m.obs_hours
    r = dict(monthly={int(k): {c: (float(v) if c != 'days' else int(v)) for c, v in row.items()} for k, row in m.iterrows()},
             humpback_months=sorted(HUMP.get(st, [])), fish_chorus_months=sorted(FISH.get(st, [])))
    r['humpback_vs_other'] = {c: ratio(g, HUMP[st], c) for c in ('ev', 'proxy')}
    if st in FISH: r['fish_chorus_vs_other'] = {c: ratio(g, FISH[st], c) for c in ('ev', 'proxy')}
    out['stations'][st] = r
json.dump(out, open('results/season.json', 'w'), indent=1)
for st, r in out['stations'].items():
    print(st, 'months', sorted(r['monthly']), '| humpback ev', r['humpback_vs_other']['ev'], '| proxy', (r['humpback_vs_other']['proxy'] or {}).get('ratio'),
          '| fish ev', (r.get('fish_chorus_vs_other') or {}).get('ev'))
