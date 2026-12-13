"""Check 2 of PREREG_INTERP.md: which minutes drive a window's estimate?

Each observed minute is hidden in turn (all 25 bands set to missing, as the model treats a missing minute) and the change of
the window share is measured. The change is split into bookkeeping (the hidden minute's cells leave the energy-weighted
average while the network's reading of the other cells stays) and context (the network's reading of the remaining minutes
changes): d_share = d_def + d_ctx. Also: the change of the peak minute's own fraction when another minute is hidden, the change
of the true share and of the absolute error, and the change of evidence.

Sets: S = 2,000 fresh held-out mixtures with exactly one added passage and all 15 minutes observed (offsets from the passage's
peak minute; vessel-cluster bootstrap); R = the 690 real detections (offsets from the loudest minute; station-day bootstrap).
Decision rule and expectations: PREREG_INTERP.md (committed before this script was written).

Usage: NT=2 python scripts/41_minute_occlusion.py --data $SA [--runs <8 run dirs>] [--device mps] [--quick]
Output: results/interp_minutes.json, results/interp_minutes.csv
"""
import argparse, json, os, sys, time, resource
import numpy as np, pandas as pd, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from interp_lib import ROOT, default_runs, load_models, energy, infer, fresh_heldout, real_events, clusters_of, boot, triple

torch.set_num_threads(int(os.environ.get('NT', 2)))
ap = argparse.ArgumentParser()
ap.add_argument('--data', required=True); ap.add_argument('--runs', nargs='+', default=None)
ap.add_argument('--device', default='mps' if torch.backends.mps.is_available() else 'cpu')
ap.add_argument('--n_s', type=int, default=2000); ap.add_argument('--n_models', type=int, default=8)
ap.add_argument('--n_boot', type=int, default=1000)
ap.add_argument('--quick', action='store_true', help='smoke test: 150 synthetic and 40 real windows, 2 models, no files written')
a = ap.parse_args()
if a.quick: a.n_s, a.n_models, a.n_boot = 150, 2, 200
os.chdir(ROOT); t_start = time.time()
models = load_models(a.runs or default_runs(), a.device, a.n_models)
OFFS = list(range(-7, 8))


def broadband(X):
    E = np.where(np.isfinite(X), 10 ** (np.asarray(X, np.float64) / 10), 0).sum(2)
    return np.where(np.isfinite(X).any(2), 10 * np.log10(np.maximum(E, 1e-300)), -np.inf)


def occlude(X, fcell=None, min_left=5):
    """Hide each observed minute in turn (only where >= min_left observed minutes remain). Returns per-pair rows."""
    t0 = time.time()
    n = len(X); obs = np.isfinite(X).any(2); nobs = obs.sum(1)
    F0, S0, P0 = infer(models, X, a.device); E = energy(X)
    wi, ki = np.nonzero(obs & (nobs[:, None] - 1 >= min_left))
    Xo = X[wi].copy(); Xo[np.arange(len(wi)), ki] = np.nan
    Fk, Sk, Pk = infer(models, Xo, a.device)
    del Xo
    keep = np.ones((len(wi), 15)); keep[np.arange(len(wi)), ki] = 0
    Ew = E[wi] * keep[:, :, None]; den = np.maximum(Ew.sum((1, 2)), 1e-300)
    s_minus_f0 = (F0[wi] * Ew).sum((1, 2)) / den                      # other minutes, unchanged reading
    s_k = (Fk * Ew).sum((1, 2)) / den
    rows = dict(w=wi, k=ki, d_share=Sk - S0[wi], d_def=s_minus_f0 - S0[wi], d_ctx=s_k - s_minus_f0,
                d_evidence=Pk - P0[wi], detected_before=P0[wi] > .5, detected_after=Pk > .5,
                share_check=np.abs(s_k - Sk))
    loud = np.argmax(broadband(X), 1)
    rows['off_loud'] = ki - loud[wi]
    El = E[wi, loud[wi]]; rows['d_loud_reading'] = np.where(ki != loud[wi], ((Fk[np.arange(len(wi)), loud[wi]] - F0[wi, loud[wi]]) * El).sum(1) /
                                                            np.maximum(El.sum(1), 1e-300), np.nan)
    if fcell is not None:
        Pm = fcell * E                                                     # added passage energy per cell (relative units)
        pm = Pm.sum(2); peak = np.argmax(pm, 1)
        rows['off_peak'] = ki - peak[wi]
        rows['ship_minute'] = (fcell[wi, ki] > 0).any(1)
        rows['ship_frac_minute'] = pm[wi, ki] / np.maximum(E[wi, ki].sum(1), 1e-300)
        Ep = E[wi, peak[wi]]
        rows['d_peak_reading'] = np.where(ki != peak[wi], ((Fk[np.arange(len(wi)), peak[wi]] - F0[wi, peak[wi]]) * Ep).sum(1) /
                                          np.maximum(Ep.sum(1), 1e-300), np.nan)
        truth = Pm.sum((1, 2)) / E.sum((1, 2))
        t_k = (Pm[wi] * keep[:, :, None]).sum((1, 2)) / den
        rows['d_truth'] = t_k - truth[wi]
        rows['d_abs_err'] = np.abs(np.clip(Sk, 0, 1) - t_k) - np.abs(np.clip(S0[wi], 0, 1) - truth[wi])
        rows['peak_is_loud'] = (peak == loud)[wi]
    print(f'  {len(X)} windows, {len(wi)} hidden minutes, {time.time() - t0:.0f}s', flush=True)
    return {k: np.asarray(v) for k, v in rows.items()}, dict(S0=S0, P0=P0)


def by_offset(rows, off_key, clusters_w, metrics, extra_masks=()):
    """Mean |metric| (and signed mean for d_evidence) by offset -7..+7 and |offset| > 7, with cluster-bootstrap CIs."""
    off = rows[off_key]; cl = clusters_w[rows['w']]
    groups = [(str(o), off == o) for o in OFFS] + [('|off|>7', np.abs(off) > 7)] + list(extra_masks)
    masks = np.stack([g for _, g in groups], 1)
    names, vals = [], []
    for m in metrics:
        names.append('abs_' + m); vals.append(np.abs(rows[m]))
        if m in ('d_evidence', 'd_share', 'd_abs_err', 'd_ctx'): names.append(m); vals.append(rows[m])
    V = np.stack(vals, 1); fin = np.isfinite(V)
    est, b = boot(np.where(fin, V, 0), masks, cl, a.n_boot, seed=3)
    # NaN entries (peak reading at the peak itself) are excluded through the masks below
    out = {}
    for gi, (gname, g) in enumerate(groups):
        r = dict(n=int(g.sum()))
        for j, nm in enumerate(names):
            ok = g & fin[:, j]
            if ok.sum() == 0: continue
            if ok.sum() != g.sum():                                      # recompute on the finite rows only
                e2, b2 = boot(V[:, j], ok, cl, a.n_boot, seed=3); r[nm] = triple(e2[0, 0], b2[:, 0, 0])
            else:
                r[nm] = triple(est[j, gi], b[:, j, gi])
        out[gname] = r
    return out


def ratio(rows, clusters_w, key, num_mask, den_mask, seed=4):
    v = np.abs(rows[key]); ok = np.isfinite(v)
    est, b = boot(np.where(ok, v, 0), np.stack([num_mask & ok, den_mask & ok], 1), clusters_w[rows['w']], a.n_boot, seed=seed)
    e = est[0, 0] / max(est[0, 1], 1e-300); bb = b[:, 0, 0] / np.maximum(b[:, 0, 1], 1e-300)
    return dict(num=triple(est[0, 0], b[:, 0, 0]), den=triple(est[0, 1], b[:, 0, 1]), ratio=triple(e, bb),
                n_num=int((num_mask & ok).sum()), n_den=int((den_mask & ok).sum()))


def classify(r, extra=None):
    """>= 2 with CI lower bound > 1 -> context; < 1.5 -> local; else weak (PREREG_INTERP.md)."""
    rs = [r] + ([extra] if extra else [])
    if all(x['ratio'][0] >= 2 and x['ratio'][1] > 1 for x in rs): return 'context'
    if all(x['ratio'][0] < 1.5 for x in rs): return 'local'
    return 'weak'


out = dict(prereg='PREREG_INTERP.md (commit 1b5ac47, written before this script)', models=len(models), device=a.device,
           threads=torch.get_num_threads(),
           definitions=dict(d_share='share with minute k hidden - share', d_def='bookkeeping: share over the other minutes with the unchanged reading - share',
                            d_ctx='context: change of the network reading of the remaining minutes (d_share = d_def + d_ctx)',
                            d_peak_reading='change of the peak minute\'s own energy-weighted fraction when another minute is hidden',
                            d_truth='true share over the remaining minutes - true share', d_abs_err='|error| after - |error| before',
                            off_peak='k - minute with the most added passage energy', off_loud='k - loudest minute (broadband)',
                            ship_minute='minute k holds added ship energy (passage fraction > 0 in any band)'))

# ---------- S: single-passage held-out mixtures ----------
t0 = time.time()
S = fresh_heldout(a.n_s, seed=4141, overrides={'p_passage': 1.0, 'count_p': (1.0, 0.0, 0.0)}, full_only=True)
assert (S['wtype'] >= 2).all() and (S['present'] > 0).all()
print(f"S: {len(S['dB'])} single-passage windows generated in {time.time() - t0:.0f}s", flush=True)
cS = clusters_of(S['hull'])
rS, baseS = occlude(S['dB'], S['fcell'])
ship = rS['ship_minute']; offp = rS['off_peak']; nonpeak = offp != 0
flank = ship & nonpeak & (np.abs(offp) >= 1) & (np.abs(offp) <= 3)
metricsS = ['d_share', 'd_def', 'd_ctx', 'd_peak_reading', 'd_truth', 'd_abs_err', 'd_evidence']
resS = dict(n_windows=int(len(S['dB'])), n_hidden_minutes=int(len(rS['w'])), bootstrap='vessel clusters (hull id)',
            n_clusters=int(cS.max() + 1), seed=4141, recipe='B2, one passage per window, all 15 minutes observed, split val',
            share_check_max_abs=float(rS['share_check'].max()),
            base=dict(mean_share=float(baseS['S0'].mean()), detection_rate=float((baseS['P0'] > .5).mean()),
                      mean_ship_minutes=float(np.bincount(rS['w'], ship).mean()),
                      peak_is_loudest_minute=float(np.bincount(rS['w'], rS['peak_is_loud']).astype(bool).mean())),
            by_offset_from_peak=by_offset(rS, 'off_peak', cS, metricsS,
                                          extra_masks=[('ship minute (non-peak)', ship & nonpeak), ('no ship minute', ~ship),
                                                       ('ship flank |off| 1-3', flank), ('peak minute', ~nonpeak)]),
            by_offset_from_loudest=by_offset(rS, 'off_loud', cS, ['d_share', 'd_ctx', 'd_loud_reading', 'd_evidence']))
pk = rS['off_peak'] == 0
resS['peak_hidden'] = dict(still_detected=float(rS['detected_after'][pk & rS['detected_before']].mean()),
                           n_detected_before=int((pk & rS['detected_before']).sum()))
R_ship = ratio(rS, cS, 'd_ctx', flank, ~ship)
Q = ratio(rS, cS, 'd_peak_reading', flank, ~ship, seed=5)
nl = np.abs(rS['off_loud'])
NF_S = ratio(rS, cS, 'd_ctx', (nl >= 1) & (nl <= 3), nl >= 5, seed=6)
resS['R_ship'] = R_ship; resS['Q_peak_reading'] = Q; resS['near_far_loudest'] = NF_S
out['single_passage_heldout'] = resS

# ---------- R: real detections ----------
W, meta = real_events(a.data)
if a.quick: W, meta = W[:40], meta.iloc[:40]
cR = np.unique((meta.station + '|' + meta.t_start.dt.strftime('%Y-%m-%d')).to_numpy(), return_inverse=True)[1]
print(f'R: {len(W)} real detections, {cR.max() + 1} station-days', flush=True)
rR, baseR = occlude(W)
nlR = np.abs(rR['off_loud'])
NF_R = ratio(rR, cR, 'd_ctx', (nlR >= 1) & (nlR <= 3), nlR >= 5, seed=7)
NF_R_ev = ratio(rR, cR, 'd_evidence', (nlR >= 1) & (nlR <= 3), nlR >= 5, seed=8)
lk = rR['off_loud'] == 0
resR = dict(n_windows=int(len(W)), n_windows_with_hidden_minutes=int(len(np.unique(rR['w']))), n_hidden_minutes=int(len(rR['w'])),
            bootstrap='station-days', n_clusters=int(cR.max() + 1), share_check_max_abs=float(rR['share_check'].max()),
            note='only minutes whose hiding leaves >= 5 observed minutes (the training minimum); windows with 5 observed minutes drop out',
            base=dict(mean_share=float(baseR['S0'].mean()), detection_rate=float((baseR['P0'] > .5).mean()),
                      evidence_vs_parquet_max_abs=float(np.abs(baseR['P0'] - meta.evidence.to_numpy()).max())),
            by_offset_from_loudest=by_offset(rR, 'off_loud', cR, ['d_share', 'd_def', 'd_ctx', 'd_loud_reading', 'd_evidence']),
            loudest_hidden=dict(still_detected=float(rR['detected_after'][lk & rR['detected_before']].mean()),
                                n_detected_before=int((lk & rR['detected_before']).sum())),
            near_far_loudest=NF_R, near_far_loudest_evidence=NF_R_ev)
out['real_detections'] = resR

# ---------- decisions (pre-registered) ----------
rS_read = classify(R_ship, Q)
reading = {'context': 'USES THE RISE AND FALL', 'local': 'PEAK ONLY', 'weak': 'WEAK CONTEXT USE'}[rS_read]
out['decision'] = dict(reading=reading, R_ship=R_ship['ratio'], Q_peak_reading=Q['ratio'],
                       rule='R_ship and Q >= 2 with CI lower bound > 1 -> USES THE RISE AND FALL; both < 1.5 -> PEAK ONLY; else WEAK CONTEXT USE',
                       near_far_S=NF_S['ratio'], near_far_S_reading=classify(NF_S),
                       near_far_R=NF_R['ratio'], near_far_R_reading=classify(NF_R),
                       real_loudest_hidden_still_detected=resR['loudest_hidden']['still_detected'])
out['expectation'] = ('Prereg: |d_share| largest at offset 0 (mostly bookkeeping), near zero for ship-free minutes; WEAK CONTEXT USE or '
                      'USES THE RISE AND FALL with R_ship about 1.5-3 and |d_ctx| at +-1 <= 0.01; R near/far > 1; >= 80% of '
                      'detections survive hiding the loudest minute.')
out['departures'] = []
out['seconds_total'] = round(time.time() - t_start, 1)
out['peak_rss_mb'] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 1)
if a.device == 'mps': out['mps_driver_mb'] = round(torch.mps.driver_allocated_memory() / 1e6, 1)
print(json.dumps(out['decision'], indent=1))
for o in ('-3', '-1', '0', '1', '3', 'ship flank |off| 1-3', 'no ship minute'):
    r = resS['by_offset_from_peak'][o]
    print(f"  S off {o:>22}: n {r['n']:5d} |dS| {r['abs_d_share'][0]:.4f} |def| {r['abs_d_def'][0]:.4f} |ctx| {r['abs_d_ctx'][0]:.4f}"
          f" |dpeak| {r.get('abs_d_peak_reading', [np.nan])[0]:.4f} |dEv| {r['abs_d_evidence'][0]:.4f}")
for o in ('-2', '-1', '0', '1', '2', '|off|>7'):
    r = resR['by_offset_from_loudest'].get(o)
    if r: print(f"  R off {o:>8}: n {r['n']:5d} |dS| {r['abs_d_share'][0]:.4f} |ctx| {r['abs_d_ctx'][0]:.4f} |dEv| {r['abs_d_evidence'][0]:.4f}")
if a.quick: sys.exit(0)
json.dump(out, open('results/interp_minutes.json', 'w'), indent=1)
rows = []
for sname, key in (('single_passage_heldout', 'by_offset_from_peak'), ('single_passage_heldout', 'by_offset_from_loudest'),
                   ('real_detections', 'by_offset_from_loudest')):
    for g, m in out[sname][key].items():
        r = dict(set=sname, relative_to=key.replace('by_offset_from_', ''), group=g, n=m['n'])
        for k, v in m.items():
            if k == 'n': continue
            r[k], r[k + '_lo'], r[k + '_hi'] = v
        rows.append(r)
pd.DataFrame(rows).to_csv('results/interp_minutes.csv', index=False)
print('wrote results/interp_minutes.json and .csv', out['seconds_total'], 's')
