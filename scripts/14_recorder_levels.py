"""R6 Recorder-relative total sound. Raw export dB differ by ~20 dB between recorder units at one station, so a map of raw levels
maps recorder gain. Per recorder and band we compute percentiles of the minute levels (L10 = level exceeded 10% of the time,
L50 median, L90 exceeded 90% of the time) and the gain-free spreads L50 − L90 (how far the typical minute sits above the quiet
floor) and L10 − L50 (how far loud minutes rise above the typical one), for each band and for the broadband level.

Pre-registered (CHANGELOG.md, R6): the total-sound map uses broadband L50 − L90 per station (minute-weighted over its recorders);
raw export dB only within one recorder.
Usage: python scripts/14_recorder_levels.py --data $SA
Output: results/recorder_levels.json, results/recorder_units.csv
"""
import argparse, json, os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from wu.realwin import iter_recorders, blank_above_nyquist, rate_of

ap = argparse.ArgumentParser(); ap.add_argument('--data', required=True); a = ap.parse_args()
D = pd.read_parquet('results/real_windows_G3.parquet')
units, lev = [], {}
for gr in iter_recorders(a.data):
    X = blank_above_nyquist(gr['X'], gr['recorder'])
    ok = np.isfinite(X[:, 0]) & ~gr['bad']; X = X[ok].astype(np.float64)
    bb = 10 * np.log10(np.where(np.isfinite(X), 10 ** (X / 10), 0).sum(1))
    p = lambda v, q: float(np.nanpercentile(v, q))
    band = {b: dict(L10=p(X[:, b], 90), L50=p(X[:, b], 50), L90=p(X[:, b], 10)) for b in range(25)}
    key = f"{gr['station']} | {gr['recorder']}"
    lev[key] = dict(minutes=int(ok.sum()), broadband=dict(L10=p(bb, 90), L50=p(bb, 50), L90=p(bb, 10)),
                    bands={b: dict(v, L50_minus_L90=v['L50'] - v['L90'], L10_minus_L50=v['L10'] - v['L50']) for b, v in band.items()})
    lev[key]['broadband'].update(L50_minus_L90=lev[key]['broadband']['L50'] - lev[key]['broadband']['L90'],
                                 L10_minus_L50=lev[key]['broadband']['L10'] - lev[key]['broadband']['L50'])
    t = gr['t0'] + pd.to_timedelta(np.nonzero(ok)[0], unit='min')
    w = D[(D.station == gr['station']) & (D.recorder == gr['recorder'])]
    others = sorted(set(D[D.recorder == gr['recorder']].station) - {gr['station']})
    units.append(dict(station=gr['station'], recorder=gr['recorder'], sample_rate_hz=rate_of(gr['recorder']), also_at=';'.join(others),
                      minutes=int(ok.sum()), first=str(t.min()), last=str(t.max()), windows=len(w),
                      median_obs_per_window=float(w.n_obs.median()) if len(w) else np.nan,
                      L50_broadband_raw=lev[key]['broadband']['L50'], L50_minus_L90=lev[key]['broadband']['L50_minus_L90'],
                      L10_minus_L50=lev[key]['broadband']['L10_minus_L50']))
    print(key[:55], {k: round(v, 1) for k, v in lev[key]['broadband'].items()}, flush=True)
U = pd.DataFrame(units); U.to_csv('results/recorder_units.csv', index=False)
st = {}
for s, g in U.groupby('station'):
    w = g.minutes / g.minutes.sum()
    st[s] = dict(recorders=int(len(g)), L50_minus_L90=float((g.L50_minus_L90 * w).sum()), L10_minus_L50=float((g.L10_minus_L50 * w).sum()),
                 raw_L50_range=[float(g.L50_broadband_raw.min()), float(g.L50_broadband_raw.max())],
                 spread_range_L50_minus_L90=[float(g.L50_minus_L90.min()), float(g.L50_minus_L90.max())])
multi = {s: v for s, v in st.items() if v['recorders'] > 1}
out = dict(recorders=lev, stations=st,
           within_station_spread_db={s: dict(raw_L50=v['raw_L50_range'][1] - v['raw_L50_range'][0],
                                             L50_minus_L90=v['spread_range_L50_minus_L90'][1] - v['spread_range_L50_minus_L90'][0]) for s, v in multi.items()})
json.dump(out, open('results/recorder_levels.json', 'w'), indent=1)
print(U[['station', 'recorder', 'sample_rate_hz', 'also_at', 'minutes', 'median_obs_per_window', 'L50_broadband_raw', 'L50_minus_L90', 'L10_minus_L50']].round(1).to_string(index=False))
print(json.dumps(out['within_station_spread_db'], indent=1)); print({s: round(v['L50_minus_L90'], 1) for s, v in st.items()})
