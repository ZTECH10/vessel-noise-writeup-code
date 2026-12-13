"""R4 Season/traffic rival to the 2x held-out effect. Each held-out 9-day block is compared with the training blocks next to it on
the same recorder (within 1 block, and within 2 blocks), so season and traffic are nearly matched.

Pre-registered (CHANGELOG.md, R4): ratio (held-out rate / neighbouring training rate, events per observed minute) with a 95%
interval from a bootstrap over recording days (stratified: held-out and neighbour days resampled separately) above 1 →
the memorisation reading survives the season/traffic rival; interval including 1 → season/traffic cannot be excluded.
Also reported: the share of held-out real windows (nothing added) with evidence > .5.
Usage: python scripts/12_adjacent_blocks.py      Output: results/adjacent_blocks.json
"""
import json
import numpy as np, pandas as pd

rng = np.random.default_rng(0); BLOCK = 9 * 1440; NB = 1000
D = pd.read_parquet('results/real_windows_G3.parquet'); D['ev'] = D.evidence > .5
B = pd.read_csv('results/blocks.csv', parse_dates=['start'])
D['rk'] = D.station + '|' + D.recorder; B['rk'] = B.station + '|' + B.recorder
t0 = B[B.block == 0].set_index('rk').start
D['block'] = ((D.t_start - D.rk.map(t0)).dt.total_seconds() // 60 // BLOCK).astype(int)
D = D.merge(B[['rk', 'block', 'held_out']], on=['rk', 'block'])
D['day'] = D.rk + '|' + D.t_start.dt.strftime('%Y-%m-%d')


def stratified(a, b, col='ev'):
    """rate ratio a/b (events per observed minute) with a day bootstrap stratified by group"""
    out = []
    da = a.groupby('day').agg(e=(col, 'sum'), m=('n_obs', 'sum')); db = b.groupby('day').agg(e=(col, 'sum'), m=('n_obs', 'sum'))
    ea, ma, eb, mb = da.e.to_numpy(float), da.m.to_numpy(float), db.e.to_numpy(float), db.m.to_numpy(float)
    est = (ea.sum() / ma.sum()) / (eb.sum() / mb.sum()) if eb.sum() else None          # None: no neighbour events
    ia, ib = rng.integers(0, len(da), (NB, len(da))), rng.integers(0, len(db), (NB, len(db)))
    den = eb[ib].sum(1) / mb[ib].sum(1)
    v = np.where(den > 0, (ea[ia].sum(1) / ma[ia].sum(1)) / np.where(den > 0, den, 1), np.inf)
    lo, hi = np.percentile(v, 2.5), np.percentile(v, 97.5)
    ci = [float(lo) if np.isfinite(lo) else None, float(hi) if np.isfinite(hi) else None]   # None: unbounded (too few events)
    return dict(ratio=None if est is None else float(est), ci95=ci, held_out_days=int(len(da)),
                neighbour_days=int(len(db)), held_out_events=int(ea.sum()), neighbour_events=int(eb.sum()),
                held_out_rate_per_24h_obs=float(ea.sum() / ma.sum() * 1440), neighbour_rate_per_24h_obs=float(eb.sum() / mb.sum() * 1440))


out = {}
for dist in (1, 2):
    hsel, nsel = [], []
    for rk, g in D.groupby('rk'):
        hb = set(g.block[g.held_out]); tb = set(g.block[~g.held_out])
        for b in hb:
            nbrs = {x for x in range(b - dist, b + dist + 1) if x != b and x in tb}
            if nbrs: hsel.append((rk, b)); nsel += [(rk, x) for x in nbrs]
    hk = pd.MultiIndex.from_tuples(hsel, names=['rk', 'block']); nk = pd.MultiIndex.from_tuples(sorted(set(nsel)), names=['rk', 'block'])
    idx = pd.MultiIndex.from_frame(D[['rk', 'block']])
    a, b = D[idx.isin(hk)], D[idx.isin(nk)]
    r = dict(held_out_blocks=len(hsel), neighbour_blocks=len(set(nsel)), pooled=stratified(a, b))
    r['by_recorder'] = {}
    for rk in sorted(set(x[0] for x in hsel)):
        aa, bb = a[a.rk == rk], b[b.rk == rk]
        if aa.ev.sum() + bb.ev.sum() >= 5: r['by_recorder'][rk] = stratified(aa, bb)
    out[f'within_{dist}_blocks'] = r
    print(dist, r['held_out_blocks'], r['neighbour_blocks'], r['pooled'])
ho = D[D.held_out]
out['held_out_real_windows'] = dict(windows=int(len(ho)), with_evidence_gt_0_5=int(ho.ev.sum()), fraction=float(ho.ev.mean()),
                                    note='real held-out windows, nothing added; compare the 1.8% false-alarm rate on held-out mixtures, which carry added non-ship sound')
out['all_real_windows_fraction'] = float(D.ev.mean())
json.dump(out, open('results/adjacent_blocks.json', 'w'), indent=1)
for k, v in out['within_1_blocks']['by_recorder'].items(): print(k[:50], v['ratio'], v['ci95'], v['held_out_events'], v['neighbour_events'])
print(out['held_out_real_windows'])
