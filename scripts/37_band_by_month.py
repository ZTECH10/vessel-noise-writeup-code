"""Shipping-band sound over time, for Figure 5f (top strip): L50 - L90 of the minute level of the energy mean of the 63.1 and
125.9 Hz decidecade bands (dB, within each unit), per station, unit and calendar month — the definition of Figure 5a
(scripts/35_pressure_map.py), on the same time base: the minutes of real windows in held-out time (9-day blocks never used
for training or tuning; results/blocks.csv).
Minimum, fixed before looking at the result: a unit-month counts only with >= 24 observed hours (1,440 minutes); a station-month
is the minute-weighted mean of its counted unit-months. Also written: the Spearman rank correlation, across station-months that
have both, between this level and the held-out detection rate per observed hour of the same station-month
(results/station_month_heldout_rates.csv), pooled and within stations (descriptive; not pre-registered).
Light: one unit at a time, NT threads.
Usage: NT=2 python scripts/37_band_by_month.py --data $SA
Output: results/band_by_month.csv (unit rows and station rows), results/band_by_month_summary.json
"""
import argparse, json, os, resource, sys, time
import numpy as np, pandas as pd
from scipy.stats import spearmanr
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from wu.realwin import iter_recorders, blank_above_nyquist

MIN_MINUTES = 1440
ap = argparse.ArgumentParser(); ap.add_argument('--data', required=True); a = ap.parse_args()
t0 = time.time()
D = pd.read_parquet('results/real_windows_G3.parquet', columns=['station', 'recorder', 't_start'])
B = pd.read_csv('results/blocks.csv', parse_dates=['start']); B['rk'] = B.station + '|' + B.recorder; D['rk'] = D.station + '|' + D.recorder
st0 = B[B.block == 0].set_index('rk').start
D['block'] = ((D.t_start - D.rk.map(st0)).dt.total_seconds() // 60 // (9 * 1440)).astype(int)
H = D.merge(B[['rk', 'block', 'held_out']], on=['rk', 'block']); H = H[H.held_out]
rows = []
for gr in iter_recorders(a.data, stations=set(H.station)):
    h = H[(H.station == gr['station']) & (H.recorder == gr['recorder'])]
    if not len(h): continue
    X = blank_above_nyquist(gr['X'], gr['recorder'])
    off = ((h.t_start - gr['t0']) / pd.Timedelta(minutes=1)).astype(int).to_numpy()
    idx = np.unique((off[:, None] + np.arange(15)[None]).ravel()); idx = idx[idx < len(X)]     # minutes of held-out windows
    E = 10 ** (X[idx][:, [3, 6]].astype(np.float64) / 10); lf = 10 * np.log10(E.mean(1))         # 63.1 and 125.9 Hz bands
    ok = np.isfinite(lf); mon = (gr['t0'] + pd.to_timedelta(idx[ok], unit='min')).to_period('M').astype(str)
    df = pd.DataFrame(dict(month=mon, v=lf[ok]))
    for m, g in df.groupby('month'):
        n = len(g)
        rows.append(dict(level='unit', station=gr['station'], unit=gr['recorder'], month=m, n_minutes=n,
                         l50_minus_l90_db=float(np.percentile(g.v, 50) - np.percentile(g.v, 10)) if n >= MIN_MINUTES else np.nan))
    del X
U = pd.DataFrame(rows)
S = (U.dropna(subset=['l50_minus_l90_db']).assign(w=lambda d: d.n_minutes, wv=lambda d: d.n_minutes * d.l50_minus_l90_db)
     .groupby(['station', 'month']).agg(n_minutes=('w', 'sum'), wv=('wv', 'sum')).reset_index())
S['l50_minus_l90_db'] = S.wv / S.n_minutes; S = S.drop(columns='wv').assign(level='station', unit='')
out = pd.concat([U, S[U.columns]], ignore_index=True)
out.round(4).to_csv('results/band_by_month.csv', index=False)
R = pd.read_csv('results/station_month_heldout_rates.csv')[['station', 'month', 'per_obs_hour']]
J = S.merge(R, on=['station', 'month']).dropna(subset=['per_obs_hour'])
pooled = spearmanr(J.l50_minus_l90_db, J.per_obs_hour)
within = []
for stn, g in J.groupby('station'):
    if len(g) >= 4:
        r = spearmanr(g.l50_minus_l90_db, g.per_obs_hour); within.append(dict(station=stn, n=int(len(g)), rho=float(r.statistic)))
wm = float(np.average([w['rho'] for w in within], weights=[w['n'] for w in within])) if within else None
summ = dict(definition='L50 - L90 (dB) of the 63.1 + 125.9 Hz energy mean, held-out minutes, within each unit; station-month = '
            'minute-weighted mean of unit-months with >= 1,440 observed minutes', min_minutes=MIN_MINUTES,
            unit_months=int(len(U)), unit_months_counted=int(U.l50_minus_l90_db.notna().sum()), station_months=int(len(S)),
            spearman_vs_heldout_detection_rate=dict(pooled=dict(rho=float(pooled.statistic), p=float(pooled.pvalue), n=int(len(J))),
                                                     within_station=within, within_station_weighted_mean=wm,
                                                     note='descriptive, not pre-registered; station-months with both values'),
            seconds=round(time.time() - t0, 1), peak_rss_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 1))
json.dump(summ, open('results/band_by_month_summary.json', 'w'), indent=1); print(json.dumps(summ, indent=1))
