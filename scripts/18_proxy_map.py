"""R10 Model-free proxy next to the model's events. Proxy: >= 2 consecutive observed minutes > 3 dB above the window's median
broadband level (fresh DESIGN fact 6), computed on the same windows (scripts/09b_window_features.py).

Per station: proxy windows and model events per observed hour, with a 95% interval from resampling recording days (none below
5 day clusters); model events also from held-out time only (the map's default layer). Overlap both ways. Station rank correlation
of the two rates (Spearman, with n and p).
Pre-registered (CHANGELOG.md, R10): expected P(proxy | event) > .7, P(event | proxy) < .05, weak station agreement.
Usage: python scripts/18_proxy_map.py      Output: results/proxy_map.json
"""
import json, os, sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from wu.realwin import day_boot_ratio

D = pd.read_parquet('results/real_windows_G3.parquet')
F = pd.read_parquet('results/window_features.parquet', columns=['station', 'recorder', 't_start', 'proxy'])
D = D.merge(F, on=['station', 'recorder', 't_start']); D['ev'] = D.evidence > .5
D['day'] = D.station + '|' + D.recorder + '|' + D.t_start.dt.strftime('%Y-%m-%d')
B = pd.read_csv('results/blocks.csv', parse_dates=['start']); B['rk'] = B.station + '|' + B.recorder; D['rk'] = D.station + '|' + D.recorder
t0 = B[B.block == 0].set_index('rk').start
D['block'] = ((D.t_start - D.rk.map(t0)).dt.total_seconds() // 60 // (9 * 1440)).astype(int)
D = D.merge(B[['rk', 'block', 'held_out']], on=['rk', 'block'])


def rate(g, col):
    est, lo, hi, k = day_boot_ratio(g[col].to_numpy(float), g.n_obs.to_numpy(float) / 60, g.day.to_numpy())
    return dict(per_obs_hour=est, ci95=None if lo is None else [lo, hi], day_clusters=k, count=int(g[col].sum()))


out = dict(windows=int(len(D)), proxy_fraction_of_windows=float(D.proxy.mean()),
           p_proxy_given_event=float(D.proxy[D.ev].mean()), p_event_given_proxy=float(D.ev[D.proxy].mean()),
           p_event_given_no_proxy=float(D.ev[~D.proxy].mean()), events=int(D.ev.sum()), proxy_windows=int(D.proxy.sum()), stations={})
for st, g in D.groupby('station'):
    h = g[g.held_out]
    out['stations'][st] = dict(windows=int(len(g)), proxy_fraction_of_windows=float(g.proxy.mean()), proxy=rate(g, 'proxy'), events=rate(g, 'ev'),
                               events_held_out=rate(h, 'ev') if len(h) else None, held_out_windows=int(len(h)),
                               p_proxy_given_event=float(g.proxy[g.ev].mean()) if g.ev.any() else None,
                               p_event_given_proxy=float(g.ev[g.proxy].mean()))
S = pd.DataFrame({k: dict(px=v['proxy']['per_obs_hour'], ev=v['events']['per_obs_hour'], days=v['events']['day_clusters'],
                          evh=(v['events_held_out'] or {}).get('per_obs_hour')) for k, v in out['stations'].items()}).T
for name, sel in (('all stations', S), ('stations with >= 30 days', S[S.days >= 30])):
    r = spearmanr(sel.px.astype(float), sel.ev.astype(float)); out[f'spearman_proxy_vs_events ({name})'] = dict(rho=float(r.statistic), p=float(r.pvalue), n=int(len(sel)))
sh = S.dropna(subset=['evh']); r = spearmanr(sh.px.astype(float), sh.evh.astype(float))
out['spearman_proxy_vs_held_out_events'] = dict(rho=float(r.statistic), p=float(r.pvalue), n=int(len(sh)))
json.dump(out, open('results/proxy_map.json', 'w'), indent=1)
print({k: v for k, v in out.items() if k != 'stations'})
for k, v in out['stations'].items():
    print(f"{k:20s} proxy {v['proxy_fraction_of_windows']:.3f} px/h {v['proxy']['per_obs_hour']:.3f} {v['proxy']['ci95']} | ev/h {v['events']['per_obs_hour']:.4f} {v['events']['ci95']} | held-out ev/h {(v['events_held_out'] or {}).get('per_obs_hour')} {(v['events_held_out'] or {}).get('ci95')} k={(v['events_held_out'] or {}).get('day_clusters')} | P(px|ev) {v['p_proxy_given_event']}")
