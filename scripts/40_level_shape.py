"""Check 1 of PREREG_INTERP.md: does the network read the level or the spectral shape of a window?

Perturbations (observed cells only): a constant +-6 / +-12 dB on every band (level change, shape kept), and a smooth tilt of
+-3 / +-6 dB per decade pivoting at 1 kHz followed by one constant per window that restores the window's broadband level as the
model computes it (shape change, level kept). For each: mean |change of share| (total, and the network's reading at fixed
energy weights), change of the detection rate (evidence > 0.5), mean |change of evidence| and change of the error vs truth.

Sets: H = 6,000 held-out mixtures from val_B2 (window bootstrap); H' = 3,000 fresh held-out mixtures that keep the added
passage energy per cell, so a tilt's true share is exact (vessel-cluster bootstrap); R = the 690 real detections (station-day
bootstrap). Decision rule and expectations: PREREG_INTERP.md (committed before this script was written).

Usage: NT=2 python scripts/40_level_shape.py --data $SA [--runs <8 run dirs>] [--device mps] [--quick]
Output: results/interp_level_shape.json, results/interp_level_shape.csv
"""
import argparse, json, os, sys, time, resource, subprocess
import numpy as np, pandas as pd, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from interp_lib import (ROOT, CENTRES, default_runs, load_models, energy, share, infer, fresh_heldout, real_events,
                        clusters_of, boot, triple)

torch.set_num_threads(int(os.environ.get('NT', 2)))
ap = argparse.ArgumentParser()
ap.add_argument('--data', required=True); ap.add_argument('--runs', nargs='+', default=None)
ap.add_argument('--val', default=os.path.join(ROOT, 'work', 'data', 'val_B2.npz'))
ap.add_argument('--device', default='mps' if torch.backends.mps.is_available() else 'cpu')
ap.add_argument('--n_h', type=int, default=6000); ap.add_argument('--n_fresh', type=int, default=3000)
ap.add_argument('--n_models', type=int, default=8); ap.add_argument('--n_boot', type=int, default=1000)
ap.add_argument('--quick', action='store_true', help='smoke test: 300 / 200 / 60 windows, 2 models, no files written')
a = ap.parse_args()
if a.quick: a.n_h, a.n_fresh, a.n_models, a.n_boot = 300, 200, 2, 200
os.chdir(ROOT); t_start = time.time()
models = load_models(a.runs or default_runs(), a.device, a.n_models)

LOG_F = np.log10(CENTRES / 1000.0)                                         # decades from 1 kHz
CONDS = [('+6 dB', 'level', 6.0), ('-6 dB', 'level', -6.0), ('+12 dB', 'level', 12.0), ('-12 dB', 'level', -12.0),
         ('+3 dB/dec', 'tilt', 3.0), ('-3 dB/dec', 'tilt', -3.0), ('+6 dB/dec', 'tilt', 6.0), ('-6 dB/dec', 'tilt', -6.0)]


def broadband_model(X):
    """Broadband level as the model's channel 5 computes it: 10 log10 of the sum over bands of each band's mean energy."""
    X = np.asarray(X, np.float64); M = np.isfinite(X)
    Eb = np.where(M, 10 ** (X / 10), 0).sum(1) / np.maximum(M.sum(1), 1)
    return 10 * np.log10(np.maximum(Eb.sum(1), 1e-300))


def perturb(X, kind, v):
    """Returns the perturbed grid, the per-band dB offset actually applied (n,25) and the uncompensated broadband change (n,)."""
    X = np.asarray(X, np.float64)
    if kind == 'level':
        off = np.full((len(X), 25), v); d_bb = np.full(len(X), v)
    else:
        g = v * LOG_F
        bb0 = broadband_model(X); bb1 = broadband_model(X + g[None, None])
        d_bb = bb1 - bb0                                                    # what a 1 kHz pivot alone does to the level
        off = g[None] - d_bb[:, None]                                       # restore the broadband level per window
    return (X + off[:, None, :]).astype(np.float32), off, d_bb


def truth_after(fcell, X, off):
    """True share after a per-band gain: sum(g*P) / sum(g*E_mix) over observed cells, P = fcell * E_mix."""
    E = energy(X) * 10 ** (off[:, None, :] / 10)
    return (fcell * E).sum((1, 2)) / np.maximum(E.sum((1, 2)), 1e-300)


def run_set(name, X, truth, present, clusters, boot_kind, fcell=None):
    """All conditions on one set; per-window rows for the bootstrap; returns the summary dict and the rows."""
    t0 = time.time()
    F0, S0, P0 = infer(models, X, a.device); E0 = energy(X)
    chk = float(np.abs(share(F0, E0) - S0).max())
    d0 = P0 > .5
    res = dict(n=int(len(X)), bootstrap=boot_kind, n_clusters=int(clusters.max() + 1),
               base=dict(mean_share=float(S0.mean()), detection_rate=float(d0.mean()), mean_evidence=float(P0.mean())),
               share_check_max_abs=chk, conditions={})
    if truth is not None:
        res['base']['rmse'] = float(np.sqrt(np.mean((np.clip(S0, 0, 1) - truth) ** 2)))
        res['base']['mean_truth'] = float(truth.mean())
    per = {}
    for cname, kind, v in CONDS:
        X1, off, d_bb = perturb(X, kind, v)
        F1, S1, P1 = infer(models, X1, a.device); E1 = energy(X1)
        net = share(F1, E1) - share(F0, E1); mech = share(F0, E1) - S0; tot = S1 - S0
        d1 = P1 > .5
        cols = dict(abs_total=np.abs(tot), abs_net=np.abs(net), signed_total=tot, signed_net=net, abs_mech=np.abs(mech),
                    d_detect=d1.astype(float) - d0, abs_d_evidence=np.abs(P1 - P0), d_evidence=P1 - P0,
                    still_detected=np.where(d0, d1, np.nan).astype(float))
        if truth is not None:
            t1 = truth if kind == 'level' else truth_after(fcell, X, off) if fcell is not None else None
            if t1 is not None:
                cols['sq_err_before'] = (np.clip(S0, 0, 1) - truth) ** 2; cols['sq_err_after'] = (np.clip(S1, 0, 1) - t1) ** 2
                cols['abs_d_truth'] = np.abs(t1 - truth)
                if kind == 'level' and fcell is not None:
                    res.setdefault('truth_level_invariance_max_abs', 0.0)
                    res['truth_level_invariance_max_abs'] = max(res['truth_level_invariance_max_abs'],
                                                                float(np.abs(truth_after(fcell, X, off) - truth).max()))
        names = list(cols); V = np.stack([cols[k] for k in names], 1)
        masks = np.stack([np.ones(len(X), bool), present > 0, present <= 0, d0], 1)
        est, b = boot(V, masks, clusters, a.n_boot, seed=1)
        out = {}
        for j, k in enumerate(names):
            g = 3 if k == 'still_detected' else 0
            out[k] = triple(est[j, g], b[:, j, g])
        for k, g in (('d_detect_with_passage', 1), ('d_detect_without_passage', 2)):
            out[k] = triple(est[names.index('d_detect'), g], b[:, names.index('d_detect'), g])
        if 'sq_err_before' in cols:
            jb, ja = names.index('sq_err_before'), names.index('sq_err_after')
            out['d_rmse'] = triple(np.sqrt(est[ja, 0]) - np.sqrt(est[jb, 0]), np.sqrt(b[:, ja, 0]) - np.sqrt(b[:, jb, 0]))
            del out['sq_err_before'], out['sq_err_after']
        out['still_detected'] = out.pop('still_detected')
        out['broadband_change_db_without_restore'] = [round(float(d_bb.mean()), 3), round(float(d_bb.std()), 3)]
        res['conditions'][cname] = out
        per[cname] = cols
        print(f'  {name} {cname:>10}: |net| {out["abs_net"][0]:.4f} |tot| {out["abs_total"][0]:.4f} '
              f'ddet {out["d_detect"][0]:+.4f} |dev| {out["abs_d_evidence"][0]:.4f}' +
              (f' dRMSE {out["d_rmse"][0]:+.4f}' if 'd_rmse' in out else ''), flush=True)
    res['seconds'] = round(time.time() - t0, 1)
    return res, per, P0


def decide(per, clusters, key, thr):
    """L = mean |key| over +-12 dB, T = over +-6 dB/dec, with the ratio's bootstrap from the same resamples."""
    Lv = 0.5 * (per['+12 dB'][key] + per['-12 dB'][key]); Tv = 0.5 * (per['+6 dB/dec'][key] + per['-6 dB/dec'][key])
    L6 = 0.5 * (per['+6 dB'][key] + per['-6 dB'][key]); T3 = 0.5 * (per['+3 dB/dec'][key] + per['-3 dB/dec'][key])
    est, b = boot(np.stack([Lv, Tv, L6, T3], 1), np.ones(len(Lv), bool), clusters, a.n_boot, seed=2)
    L, T = est[0, 0], est[1, 0]; bL, bT = b[:, 0, 0], b[:, 1, 0]
    r_TL, r_LT = T / max(L, 1e-12), L / max(T, 1e-12)
    bTL, bLT = bT / np.maximum(bL, 1e-12), bL / np.maximum(bT, 1e-12)
    loTL, loLT = np.percentile(bTL, 2.5), np.percentile(bLT, 2.5)
    if max(L, T) < thr: reading = 'NEITHER'
    elif r_TL >= 2 and loTL > 1: reading = 'SHAPE'
    elif r_LT >= 2 and loLT > 1: reading = 'LEVEL'
    else: reading = 'BOTH'
    return dict(statistic=f'mean {key}', neither_threshold=thr, L_level_12dB=triple(L, bL), T_tilt_6dBdec=triple(T, bT),
                L_level_6dB=triple(est[2, 0], b[:, 2, 0]), T_tilt_3dBdec=triple(est[3, 0], b[:, 3, 0]),
                T_over_L=triple(r_TL, bTL), L_over_T=triple(r_LT, bLT), reading=reading)


out = dict(prereg='PREREG_INTERP.md (commit 1b5ac47, written before this script)', models=len(models), device=a.device,
           threads=torch.get_num_threads(), conditions=[c[0] for c in CONDS],
           tilt_definition='band b offset s*log10(f_b/1 kHz) dB, then one constant per window restoring the model\'s broadband level',
           metrics=dict(abs_total='mean |share after - share before|', abs_net='mean |network reading change| = |share(f\', E\') - share(f, E\')|',
                        abs_mech='mean |share(f, E\') - share(f, E)| (bookkeeping: re-weighting of bands)',
                        d_detect='change of the detection rate (evidence > 0.5), all windows', abs_d_evidence='mean |evidence change|',
                        d_rmse='RMSE vs truth after - before (truth re-weighted for a tilt; unchanged for a level shift)',
                        still_detected='fraction of windows detected before that stay detected',
                        broadband_change_db_without_restore='mean and sd of the broadband change before the restoring constant (level: the shift itself)'))

# ---------- H: val_B2 ----------
d = np.load(a.val, allow_pickle=True)
idx = np.sort(np.random.default_rng(0).choice(len(d['share']), a.n_h, replace=False))
XH, yH, prH = d['dB'][idx].astype(np.float32), d['share'][idx].astype(np.float64), d['present'][idx]
print(f'H: {len(XH)} val_B2 windows', flush=True)
cH = np.arange(len(XH))
out['heldout_val_B2'], perH, _ = run_set('H', XH, yH, prH, cH, 'windows')

# ---------- H': fresh held-out draw with components ----------
t0 = time.time()
fr = fresh_heldout(a.n_fresh, seed=4040)
print(f"H': {len(fr['dB'])} fresh windows generated in {time.time() - t0:.0f}s", flush=True)
E_fr = energy(fr['dB']); y_fr = (fr['fcell'] * E_fr).sum((1, 2)) / E_fr.sum((1, 2))
cF = clusters_of(fr['hull'])
out['heldout_fresh'], perF, _ = run_set("H'", fr['dB'], y_fr, fr['present'], cF, 'vessel clusters (hull id)', fcell=fr['fcell'])
out['heldout_fresh'].update(seed=4040, recipe='B2', split='val (held-out blocks)', generated_on='cpu',
                            truth_vs_generator_share_max_abs=float(np.abs(y_fr - fr['share']).max()),
                            n_vessels=int(len(np.unique(fr['hull'][fr['hull'] != '']))),
                            note='truth recomputed from the per-cell passage fraction and the rounded dB grid (generator share is before 0.1-dB rounding)')

# ---------- R: real detections ----------
W, meta = real_events(a.data)
if a.quick: W, meta = W[:60], meta.iloc[:60]
cR = np.unique((meta.station + '|' + meta.t_start.dt.strftime('%Y-%m-%d')).to_numpy(), return_inverse=True)[1]
print(f'R: {len(W)} real detections, {cR.max() + 1} station-days', flush=True)
out['real_detections'], perR, P0R = run_set('R', W, None, np.ones(len(W)), cR, 'station-days')
out['real_detections']['base']['evidence_vs_parquet_max_abs'] = float(np.abs(P0R - meta.evidence.to_numpy()).max())

# ---------- decisions (pre-registered) ----------
dec = dict(primary_H=decide(perH, cH, 'abs_net', 0.005), secondary_H_evidence=decide(perH, cH, 'abs_d_evidence', 0.01),
           fresh_H_share=decide(perF, cF, 'abs_net', 0.005), real_share=decide(perR, cR, 'abs_net', 0.005),
           real_evidence=decide(perR, cR, 'abs_d_evidence', 0.01))
sd = {c: out['real_detections']['conditions'][c]['still_detected'][0] for c in out['conditions']}
dec['real_still_detected_min'] = dict(value=min(sd.values()), worst=min(sd, key=sd.get), robust_if_ge=0.95,
                                      robust=bool(min(sd.values()) >= 0.95))
dec['reading'] = dec['primary_H']['reading']
dec['real_reading'] = dec['real_evidence']['reading']
dec['H_and_R_agree'] = dec['primary_H']['reading'] == dec['real_evidence']['reading']
out['decision'] = dec
out['expectation'] = ('Prereg: L <= 0.005 (level small), T in 0.005-0.02, reading SHAPE most likely, NEITHER second; '
                      'R: >= 90% still detected at +-12 dB, 80-95% at +-6 dB/dec; RMSE change < 0.002 (level), 0.002-0.01 (6 dB/dec).')
out['departures'] = []
out['seconds_total'] = round(time.time() - t_start, 1)
out['peak_rss_mb'] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 1)
if a.device == 'mps': out['mps_driver_mb'] = round(torch.mps.driver_allocated_memory() / 1e6, 1)
print(json.dumps(out['decision'], indent=1))
if a.quick: sys.exit(0)
json.dump(out, open('results/interp_level_shape.json', 'w'), indent=1)
rows = []
for sname in ('heldout_val_B2', 'heldout_fresh', 'real_detections'):
    for c, m in out[sname]['conditions'].items():
        r = dict(set=sname, n=out[sname]['n'], condition=c)
        for k, v in m.items():
            if k == 'broadband_change_db_without_restore': r['bb_change_mean_db'], r['bb_change_sd_db'] = v; continue
            r[k], r[k + '_lo'], r[k + '_hi'] = v
        rows.append(r)
pd.DataFrame(rows).to_csv('results/interp_level_shape.csv', index=False)
print('wrote results/interp_level_shape.json and .csv', out['seconds_total'], 's')
