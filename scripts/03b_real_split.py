"""Real-data rates per observed minute, window spacing per station, and held-out vs training time.

* Rates: passage-like events (evidence > 0.5; strict 0.9) per 24 h of OBSERVED minutes, so that duty-cycled recorders
  (e.g. one minute in three) are comparable with continuous ones. 95% interval: bootstrap over whole recording days.
* Spacing: our windows are consecutive, non-overlapping 15-minute clock windows; we report per station the median gap between
  window starts, the median number of observed minutes per window and the duty cycle (observed / clock minutes).
* Split: each window is placed in its recorder's 9-day block (results/blocks.csv, scripts/00_blocks.py); we compare the
  share and the event rate in held-out blocks with training blocks.
Checks: station events and observed minutes add up to the totals; the pooled rate equals total events / total observed days.

Usage: python scripts/03b_real_split.py [--windows results/real_windows_G3.parquet] [--blocks results/blocks.csv]
Output: results/station_rates.csv, results/real_split.json
"""
import argparse, json
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--windows', default='results/real_windows_G3.parquet'); ap.add_argument('--blocks', default='results/blocks.csv')
ap.add_argument('--n_boot', type=int, default=1000)
a = ap.parse_args()
rng = np.random.default_rng(0)
BLOCK = 9 * 1440
D = pd.read_parquet(a.windows); D['ev'] = D.evidence > .5; D['ev9'] = D.evidence > .9
D['rk'] = D.station + '|' + D.recorder          # one recorder unit can appear at two stations
D['day'] = D.rk + '|' + D.t_start.dt.strftime('%Y-%m-%d')
B = pd.read_csv(a.blocks, parse_dates=['start'])
B['rk'] = B.station + '|' + B.recorder
t0 = B[B.block == 0].set_index('rk').start
D['block'] = ((D.t_start - D.rk.map(t0)).dt.total_seconds() // 60 // BLOCK).astype(int)
D = D.merge(B[['rk', 'block', 'held_out']], on=['rk', 'block'], how='left')
assert D.held_out.notna().all(), 'every window must fall in a known block'


def rate_ci(g, col):
    """events per 24 h observed, with a bootstrap over days"""
    d = g.groupby('day').agg(e=(col, 'sum'), m=('n_obs', 'sum'))
    e, m = d.e.to_numpy(float), d.m.to_numpy(float)
    est = e.sum() / m.sum() * 1440
    if len(d) < 2: return est, np.nan, np.nan
    idx = rng.integers(0, len(d), (a.n_boot, len(d)))
    v = e[idx].sum(1) / m[idx].sum(1) * 1440
    return est, float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


rows = []
for st, g in D.groupby('station'):
    g = g.sort_values(['recorder', 't_start'])
    gap = g.groupby('recorder').t_start.diff().dt.total_seconds().div(60).dropna()
    clock = sum((h.t_start.max() - h.t_start.min()).total_seconds() / 60 + 15 for _, h in g.groupby('recorder'))
    r, lo, hi = rate_ci(g, 'ev'); r9, _, _ = rate_ci(g, 'ev9')
    rows.append(dict(station=st, windows=len(g), days=g.day.nunique(), obs_minutes=int(g.n_obs.sum()), obs_days=g.n_obs.sum() / 1440,
                     median_gap_min=float(gap.median()) if len(gap) else np.nan, median_obs_per_window=float(g.n_obs.median()),
                     duty_cycle=float(g.n_obs.sum() / clock), events=int(g.ev.sum()), events_strict=int(g.ev9.sum()),
                     rate_obs=r, rate_obs_lo=lo, rate_obs_hi=hi, rate_obs_strict=r9,
                     rate_windows=g.ev.sum() / (len(g) * 15 / 1440)))
S = pd.DataFrame(rows)
assert S.events.sum() == D.ev.sum() and S.obs_minutes.sum() == D.n_obs.sum()
pooled = D.ev.sum() / D.n_obs.sum() * 1440
assert np.isclose(pooled, (S.rate_obs * S.obs_minutes).sum() / S.obs_minutes.sum())
S.to_csv('results/station_rates.csv', index=False)

split = {}
for name, g in (('held-out blocks', D[D.held_out == True]), ('training blocks', D[D.held_out == False])):
    r, lo, hi = rate_ci(g, 'ev')
    split[name] = dict(windows=len(g), stations=int(g.station.nunique()), share_median=float(g.share.median()),
                       share_q999=float(g.share.quantile(.999)), share_max=float(g.share.max()), share_gt_0_05=int((g.share > .05).sum()),
                       events=int(g.ev.sum()), rate_obs=r, rate_obs_lo=lo, rate_obs_hi=hi)
per_station = {}
for st, g in D.groupby('station'):
    per_station[st] = {}
    for name, h in (('held-out', g[g.held_out == True]), ('training', g[g.held_out == False])):
        if len(h):
            r, lo, hi = rate_ci(h, 'ev')
            per_station[st][name] = dict(windows=len(h), days=int(h.day.nunique()), obs_days=float(h.n_obs.sum() / 1440),
                                         events=int(h.ev.sum()), rate_obs=r, rate_obs_lo=lo, rate_obs_hi=hi)
out = dict(pooled_rate_obs=pooled, total_events=int(D.ev.sum()), total_obs_minutes=int(D.n_obs.sum()), split=split, per_station=per_station)
json.dump(out, open('results/real_split.json', 'w'), indent=1)
print(S[['station', 'windows', 'days', 'median_gap_min', 'median_obs_per_window', 'duty_cycle', 'events', 'rate_obs', 'rate_obs_lo',
         'rate_obs_hi', 'rate_windows']].round(3).to_string(index=False))
print('pooled', round(pooled, 3)); print(json.dumps(split, indent=1)); print(json.dumps(per_station))
