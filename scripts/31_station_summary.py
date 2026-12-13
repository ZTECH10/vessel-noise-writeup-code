"""One table per station for the paper and the maps (corrected windows): schedule group, coverage, library-like detections
(evidence > .5) per observed hour over all time and in held-out time only, the 24-h-trimmed rate, the model-free proxy rate,
recorder-relative total sound (broadband L50 − L90, minute-weighted over the station's units) and coordinates (both candidates
for station 13). Intervals: 95%, bootstrap over recording days, only with >= 5 day clusters; zero detections: Poisson 95% upper
bound 3/T (T = observed hours). Per-recorder rates for the appendix.
Usage: python scripts/31_station_summary.py --data $SA      Output: results/station_summary.json, results/recorder_rates.csv
"""
import argparse, json, os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from wu.realwin import day_boot_ratio

ap = argparse.ArgumentParser(); ap.add_argument('--data', required=True); a = ap.parse_args()
st = pd.read_csv(os.path.join(a.data, 'stations.csv')); st['code'] = st.site.str.extract(r'^(\d+)')[0].astype(int)
D = pd.read_parquet('results/real_windows_G3.parquet'); D['ev'] = D.evidence > .5
F = pd.read_parquet('results/window_features.parquet', columns=['station', 'recorder', 't_start', 'proxy'])
D = D.merge(F, on=['station', 'recorder', 't_start']); D['code'] = D.station.str[:2].astype(int)
D['day'] = D.station + '|' + D.recorder + '|' + D.t_start.dt.strftime('%Y-%m-%d')
B = pd.read_csv('results/blocks.csv', parse_dates=['start']); B['rk'] = B.station + '|' + B.recorder; D['rk'] = D.station + '|' + D.recorder
t0 = B[B.block == 0].set_index('rk').start
D['block'] = ((D.t_start - D.rk.map(t0)).dt.total_seconds() // 60 // (9 * 1440)).astype(int)
D = D.merge(B[['rk', 'block', 'held_out']], on=['rk', 'block'])
Q = pd.read_csv('results/qc_recorders.csv'); L = pd.read_csv('results/recorder_units.csv'); EA = json.load(open('results/edge_artefacts.json'))


def group(sched):
    s = set(sched)
    if s == {'continuous'}: return 'continuous'
    if any('13 on' in x for x in s): return '13 on / 47 off'
    if any('5 on / 5 off' in x for x in s): return '5 on / 5 off (Fish Hoek unit 201650217)'
    return 'duty-cycled: 15 on / 45 off (2015), 5 on / 15 off (2017-18)'


def rate(g, col):
    hours = g.n_obs.sum() / 60; n = int(g[col].sum())
    est, lo, hi, k = day_boot_ratio(g[col].to_numpy(float), g.n_obs.to_numpy(float) / 60, g.day.to_numpy())
    r = dict(per_obs_hour=est, count=n, obs_hours=float(hours), day_clusters=int(k), ci95=None if lo is None else [lo, hi])
    if n == 0 and hours > 0: r['poisson_upper95'] = 3 / hours
    return r


out = {}
for code, g in D.groupby('code'):
    s = st.set_index('code').loc[code]; stn = g.station.iloc[0]
    q = Q[Q.station == stn]; l = L[L.station == stn]; w = l.minutes / l.minutes.sum()
    held = g[g.held_out]
    out[stn] = dict(code=int(code), name=s.site_name, lat=float(s.latitude_candidate), lon=float(s.longitude_candidate),
                    lat_alt=None if pd.isna(s.latitude_alternative) else float(s.latitude_alternative),
                    lon_alt=None if pd.isna(s.longitude_alternative) else float(s.longitude_alternative),
                    schedule_group=group(q.schedule), recorders=int(len(q)), first=str(g.t_start.min().date()), last=str(g.t_start.max().date()),
                    days=int(g.t_start.dt.normalize().nunique()), windows=int(len(g)), obs_hours=float(g.n_obs.sum() / 60),
                    detections=rate(g, 'ev'), detections_held_out=rate(held, 'ev') if len(held) else None,
                    held_out_windows=int(len(held)), proxy=rate(g, 'proxy'),
                    trimmed_rate_per_24h=EA['stations'][stn]['trim_24h'] if EA['stations'][stn]['windows_trim_24h'] else None,
                    untrimmed_rate_per_24h=EA['stations'][stn]['untrimmed'],
                    l50_minus_l90_db=float((l.L50_minus_L90 * w).sum()), l10_minus_l50_db=float((l.L10_minus_L50 * w).sum()))
json.dump(out, open('results/station_summary.json', 'w'), indent=1, default=float)
rr = []
for (stn, rec), g in D.groupby(['station', 'recorder']):
    r = rate(g, 'ev'); h = g[g.held_out]
    rr.append(dict(station=stn, recorder=rec, windows=len(g), obs_hours=round(r['obs_hours'], 1), detections=r['count'], per_obs_hour=r['per_obs_hour'],
                   ci_lo=(r['ci95'] or [None, None])[0], ci_hi=(r['ci95'] or [None, None])[1], day_clusters=r['day_clusters'],
                   held_out_detections=int(h.ev.sum()), held_out_obs_hours=round(h.n_obs.sum() / 60, 1)))
pd.DataFrame(rr).to_csv('results/recorder_rates.csv', index=False)
for k, v in out.items():
    print(k, v['schedule_group'][:20], v['days'], round(v['detections']['per_obs_hour'], 4), v['detections']['ci95'] and np.round(v['detections']['ci95'], 4),
          v['detections'].get('poisson_upper95'), '| held', v['detections_held_out'] and (round(v['detections_held_out']['per_obs_hour'], 4), v['detections_held_out']['day_clusters']),
          '| L50-L90', round(v['l50_minus_l90_db'], 1))
