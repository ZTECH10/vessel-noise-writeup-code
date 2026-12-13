"""Relative pressure map: total sound beside the inferred vessel contribution beside an energy rule, on the same real windows.

For every real 15-minute window in held-out time (9-day blocks never used for training or tuning; results/blocks.csv):
  (a) total sound in the EU shipping-noise indicator bands (MSFD criterion D11C2, Commission Decision (EU) 2017/848: the
      decidecade bands centred at 63 and 125 Hz): L50 - L90 of the minute level of their energy mean (dB) over the held-out
      minutes of each unit, then minute-weighted over a station's units. A difference of levels within one unit, so the unknown
      calibration cancels (levels are not calibrated). The broadband L50 - L90 is kept in the output for comparison.
  (b) inferred vessel contribution: the network's predicted added share (8-model mean, results/real_windows_G3.parquet),
      averaged over the station's held-out windows.
  (c) baseline: the energy-above-floor rule tuned on training time (scripts/02c_heldout_blocks.py; floor = the tuned percentile of
      each band over the window's minutes; share = energy above the floor / all energy), on the same windows.
95% intervals for (b) and (c): bootstrap over 9-day blocks when a station has >= 5 held-out blocks, otherwise over recording days
when it has >= 5 days, otherwise none (method recorded per station). Spearman rank correlations between (a), (b), (c) across
stations and across units with held-out time.
Light: one unit at a time, NT threads, < 1 GB.
Usage: python scripts/35_pressure_map.py --data $SA
Output: results/pressure_map.json, results/pressure_map_stations.csv, results/pressure_map_units.csv
"""
import argparse, json, os, sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from wu.realwin import iter_recorders, blank_above_nyquist, broadband

ap = argparse.ArgumentParser(); ap.add_argument('--data', required=True); ap.add_argument('--n_boot', type=int, default=2000)
a = ap.parse_args()
D = pd.read_parquet('results/real_windows_G3.parquet')
B = pd.read_csv('results/blocks.csv', parse_dates=['start']); B['rk'] = B.station + '|' + B.recorder; D['rk'] = D.station + '|' + D.recorder
t0 = B[B.block == 0].set_index('rk').start
D['block'] = ((D.t_start - D.rk.map(t0)).dt.total_seconds() // 60 // (9 * 1440)).astype(int)
D = D.merge(B[['rk', 'block', 'held_out']], on=['rk', 'block'])
H = D[D.held_out].copy(); H['energy_rule'] = np.nan
P = json.load(open('results/heldout_blocks.json'))['tuning']['best_floor_percentile']

units = []; MIN = []
for gr in iter_recorders(a.data, stations=set(H.station)):
    h = H[(H.station == gr['station']) & (H.recorder == gr['recorder'])]
    if not len(h): continue
    X = blank_above_nyquist(gr['X'], gr['recorder'])
    off = ((h.t_start - gr['t0']) / pd.Timedelta(minutes=1)).astype(int).to_numpy()
    es, bb, lfb = np.empty(len(off)), [], []
    for i in range(0, len(off), 2000):                                   # chunks keep memory small
        W = np.stack([X[o:o + 15] for o in off[i:i + 2000]]).astype(np.float64)
        E = 10 ** (W / 10); ok = np.isfinite(E)
        q = np.nanpercentile(np.where(ok, E, np.nan), P, axis=1, keepdims=True)
        es[i:i + 2000] = np.where(ok, np.clip(E - q, 0, None), 0).sum((1, 2)) / np.maximum(np.where(ok, E, 0).sum((1, 2)), 1e-30)
        b = broadband(W.astype(np.float32)).ravel(); bb.append(b[np.isfinite(b)])
        lf2 = 10 * np.log10((E[..., 3] + E[..., 6]) / 2); lf = lf2.ravel(); lfb.append(lf[np.isfinite(lf)])     # 63.1 and 125.9 Hz bands
        hh = h.iloc[i:i + 2000]; cl_b = np.repeat((hh.rk + '|' + hh.block.astype(str)).to_numpy(), 15); cl_d = np.repeat((hh.rk + '|' + hh.t_start.dt.strftime('%Y-%m-%d')).to_numpy(), 15)
        okm = np.isfinite(lf); MIN.append(pd.DataFrame(dict(station=gr['station'], unit=gr['recorder'], v=lf[okm], blk=cl_b[okm], day=cl_d[okm])))
    H.loc[h.index, 'energy_rule'] = es
    bb = np.concatenate(bb); L50, L90 = np.percentile(bb, 50), np.percentile(bb, 10)
    lfb = np.concatenate(lfb); M50, M90 = np.percentile(lfb, 50), np.percentile(lfb, 10)
    units.append(dict(station=gr['station'], recorder=gr['recorder'], heldout_windows=len(h), heldout_minutes=int(len(lfb)),
                      l50_minus_l90_db=float(M50 - M90), broadband_l50_minus_l90_db=float(L50 - L90), net_share=float(h.share.mean()), energy_rule_share=float(es.mean())))
    print(gr['station'], gr['recorder'][:30], len(h), round(M50 - M90, 2), round(L50 - L90, 2), round(h.share.mean(), 5), round(es.mean(), 4), flush=True)
U = pd.DataFrame(units); MIN = pd.concat(MIN, ignore_index=True)


def tot_ci(m):
    """95% interval of the minute-weighted L50 - L90 (63 + 125 Hz) over a station's units: resample 9-day blocks (>= 5) or days
    (>= 5), recompute each unit's L50 - L90 from the resampled minutes, weight units by resampled minutes."""
    for col in ('blk', 'day'):
        if m[col].nunique() >= 5: break
    else: return None, None
    groups = {k: g for k, g in m.groupby(col)}; keys = list(groups); r_ = np.random.default_rng(1); vals = []
    for _ in range(a.n_boot // 4):
        mm = pd.concat([groups[k] for k in r_.choice(keys, len(keys))])
        per = mm.groupby('unit').v.agg(lambda x: np.percentile(x, 50) - np.percentile(x, 10)); w = mm.groupby('unit').size()
        vals.append(float((per * w).sum() / w.sum()))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))], ('9-day blocks' if col == 'blk' else 'days')
assert H.energy_rule.notna().all()

rng = np.random.default_rng(0)
def boot(g, col):
    blocks = (g.rk + '|' + g.block.astype(str)); days = g.rk + '|' + g.t_start.dt.strftime('%Y-%m-%d')
    for name, cl in (('9-day blocks', blocks), ('days', days)):
        if cl.nunique() >= 5: break
    else: return None, None, int(blocks.nunique()), int(days.nunique())
    s = g.groupby(cl)[col].agg(['sum', 'size']); v = s.to_numpy(float); m = []
    for _ in range(a.n_boot):
        i = rng.integers(0, len(v), len(v)); m.append(v[i, 0].sum() / v[i, 1].sum())
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))], name, int(blocks.nunique()), int(days.nunique())

S = {}
for stn, g in H.groupby('station'):
    u = U[U.station == stn]; w = u.heldout_minutes / u.heldout_minutes.sum()
    ci_n, how, nb, nd = boot(g, 'share'); ci_e, _, _, _ = boot(g, 'energy_rule'); ci_t, _ = tot_ci(MIN[MIN.station == stn])
    S[stn] = dict(code=int(stn[:2]), heldout_windows=int(len(g)), heldout_blocks=nb, heldout_days=nd, units=int(len(u)),
                  total_sound_l50_minus_l90_db=float((u.l50_minus_l90_db * w).sum()), total_sound_ci95=ci_t,
                  broadband_l50_minus_l90_db=float((u.broadband_l50_minus_l90_db * w).sum()),
                  net_share_mean=float(g.share.mean()), net_share_ci95=ci_n, energy_rule_share_mean=float(g.energy_rule.mean()),
                  energy_rule_share_ci95=ci_e, interval_over=how)
St = pd.DataFrame(S).T
def rho(df, x, y):
    r = spearmanr(df[x].astype(float), df[y].astype(float)); return dict(rho=float(r.statistic), p=float(r.pvalue), n=int(len(df)))
cols = dict(total='total_sound_l50_minus_l90_db', net='net_share_mean', rule='energy_rule_share_mean')
ucols = dict(total='l50_minus_l90_db', net='net_share', rule='energy_rule_share')
out = dict(total_sound='L50 - L90 (dB) of the energy mean of the 63.1 and 125.9 Hz decidecade bands (MSFD D11C2), within each unit',
           floor_percentile=P, stations=S, units=units,
           spearman_stations={f'{x}_vs_{y}': rho(St, cols[x], cols[y]) for x, y in (('total', 'net'), ('total', 'rule'), ('net', 'rule'))},
           spearman_units={f'{x}_vs_{y}': rho(U, ucols[x], ucols[y]) for x, y in (('total', 'net'), ('total', 'rule'), ('net', 'rule'))},
           note='held-out time only; stations 3 (Cape Recife) and 6 (Riy Banks) have no held-out time')
json.dump(out, open('results/pressure_map.json', 'w'), indent=1)
St.drop(columns=['net_share_ci95', 'energy_rule_share_ci95', 'total_sound_ci95']).assign(
    tot_lo=[v['total_sound_ci95'][0] if v['total_sound_ci95'] else None for v in S.values()],
    tot_hi=[v['total_sound_ci95'][1] if v['total_sound_ci95'] else None for v in S.values()],
    net_lo=[v['net_share_ci95'][0] if v['net_share_ci95'] else None for v in S.values()],
    net_hi=[v['net_share_ci95'][1] if v['net_share_ci95'] else None for v in S.values()],
    rule_lo=[v['energy_rule_share_ci95'][0] if v['energy_rule_share_ci95'] else None for v in S.values()],
    rule_hi=[v['energy_rule_share_ci95'][1] if v['energy_rule_share_ci95'] else None for v in S.values()]).to_csv('results/pressure_map_stations.csv')
U.round(6).to_csv('results/pressure_map_units.csv', index=False)
print(St.to_string()); print(json.dumps(out['spearman_stations'], indent=1)); print(json.dumps(out['spearman_units'], indent=1))
