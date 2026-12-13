"""Unseen-vessel evaluation (PREREGISTRATION.md sections 4-7).

build   : for one fold model, paired windows on held-out South African blocks (prep.npz 'val' split, B2ma background settings).
          In each window every arm gets the SAME background, level rho ~ U(-20, 10) dB, rendering random numbers and time flip;
          only the added clip differs. Each vessel clip is scaled so its observed energy = r x (background [+ uncounted piece])
          observed energy, r = 10^(rho/10): true share = r/(1+r) in every arm (matched share by construction).
          Arms: c unheard vessel | a trained clip (fold's training vessels) | b unheard clip of a heard vessel |
                bs a trained clip of the same b vessel | E nothing added | N non-ship sound only (one uncounted library piece)
          Conditions: clean (primary; E and N are the false-alarm arms) and uncounted (every vessel arm + one uncounted piece).
          Also the fold's sanity gate: single-model RMSE on 8,192 recipe-B2 validation windows (make_val.py B2 seed 106, i.e.
          val_B2's construction) drawn from the fold's TRAINED clips only, plus the RMSE on the standard val_B2.npz.
analyse : pools fold window files, applies the gate, and computes the pre-registered metrics with vessel(hull)-cluster bootstrap.

Usage:
  python eval_unseen.py build   --fold k --model runs/F0/model.pt --out windows_f0.npz
  python eval_unseen.py analyse --windows windows_f0.npz windows_f1.npz ... --out results.json
"""
import sys, os, json, time, argparse, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from gen import Generator
from model import build, predict
from holdout import apply_holdout, dose_sets, exclude_ids_dose

EDGES = np.array([0.0099, 0.02, 0.05, 0.10, 0.20, 0.35, 0.60, 0.91])
SNR_EDGES = np.array([-np.inf, -10, -5, 0, 5, 10, np.inf])
G3_SINGLE = 0.0183                               # G3 seed 2 final val_B2 (RESULTS.md / runs/G3_s2/log.txt)
GATE_TOL = {'full': 0.20, 'reduced': 0.30}
VESSEL_ARMS = ('c', 'a', 'b', 'bs')


# ------------------------------------------------------------------ window builder
def build_windows(G, arms, B):
    """arms: dict name -> (clip (B,) long tensor or None, with_piece bool). Returns dict name -> dict(dB, share, snr), station."""
    dev = G.dev
    dB, M, station = G.background(B)
    ref = torch.nanmedian(dB.reshape(B, -1), dim=1).values
    Mf = M.float()
    Ebg = torch.where(M, 10 ** ((dB - ref[:, None, None]) / 10), torch.zeros((), device=dev))
    Ebg_obs = Ebg.sum((1, 2))
    rho = G.U(B, lo=G.cfg['rho'][0], hi=G.cfg['rho'][1])               # B2ma vessel level range (-20, 10) dB
    r = 10 ** (rho / 10)
    aclip = G.amb_idx[torch.randint(len(G.amb_idx), (B,), generator=G.g, device=dev)]   # B2ma uncounted pool and rendering
    A = G.scale(G.render(aclip, torch.ones(B, device=dev), ambient=True), M, Ebg_obs, Ebg,
                rho=G.cfg['amb_rho'], mode=G.cfg['amb_rho_mode'])
    A_obs = (A * Mf).sum((1, 2))
    flip = G.U(B) < G.cfg['p_win_rev']
    state = G.g.get_state()
    out = {}
    for name, (clip, piece) in arms.items():
        Ap = A if piece else torch.zeros_like(A)
        if clip is None:
            P = torch.zeros_like(Ebg)
        else:
            G.g.set_state(state)                                           # identical rendering numbers for every arm
            C = G.render(clip, torch.ones(B, device=dev), ambient=False)
            cobs = (C * Mf).sum((1, 2))
            s = torch.where(cobs > 0, r * (Ebg_obs + (A_obs if piece else 0)) / cobs.clamp(min=1e-30), torch.zeros((), device=dev))
            P = C * s[:, None, None]
        Emix = Ebg + P + Ap
        share = (P * Mf).sum((1, 2)) / (Emix * Mf).sum((1, 2))
        occ = ((P * Mf).sum(2, keepdim=True) > 0).float() * Mf            # observed cells in the minutes the clip occupies
        snr = 10 * torch.log10((P * occ).sum(1) / (Ebg * occ).sum(1).clamp(min=1e-30))     # (B,25) dB
        snr = torch.where(torch.isfinite(snr), snr, torch.full((), -np.inf, device=dev)).max(1).values
        o = torch.round((10 * torch.log10(Emix.clamp(min=1e-30)) + ref[:, None, None]) * 10) / 10
        o = torch.where(M, o, torch.full((), float('nan'), device=dev))
        out[name] = dict(dB=torch.where(flip[:, None, None], o.flip(1), o), share=share, snr=snr)
    G.g.set_state(state); G.U(B)                                           # move on from this batch's rendering draws
    return out, station


def cycle(rng, items, N):
    """Items cycled in shuffled rounds: equal counts per item."""
    rounds = -(-N // len(items))
    return np.concatenate([rng.permutation(np.array(items, dtype=object)) for _ in range(rounds)])[:N]


def cmd_build(a):
    t0 = time.time(); dev = a.device
    F = json.load(open(a.folds)); fd = F['folds'][a.fold]
    z = np.load(a.prep); hull = z['lib_hull']; kind = z['lib_kind']
    excl = set(fd['exclude_clip_idx'])
    clips_of = {h: [int(i) for i in np.nonzero((hull == h) & (kind == 0))[0]] for h in F['class_of_hull']}
    pool = {'c': {h: clips_of[h] for h in fd['c_hulls']},
            'a': {h: [i for i in clips_of[h] if i not in excl] for h in fd['train_hulls']}}
    pool['a'] = {h: c for h, c in pool['a'].items() if c}
    b_clip = dict(zip(fd['b_hulls'], fd['b_clip_idx']))
    fold_excl = set(excl); arms_v = VESSEL_ARMS; dose = a.dose_frac is not None
    if dose:                                   # dose-response (PREREGISTRATION_DOSE.md): model trained on a vessel subset
        sets, dseed, _ = dose_sets(F, a.fold)
        excl = set(exclude_ids_dose(a.folds, a.prep, a.fold, a.dose_frac))
        pool['a'] = {h: [i for i in clips_of[h] if i not in excl] for h in sets[a.dose_frac]}
        pool['ac'] = {h: [i for i in clips_of[h] if i not in fold_excl] for h in sets[0.25]}   # trained by every dose model
        assert not any(i in excl for c in list(pool['a'].values()) + list(pool['ac'].values()) for i in c)
        arms_v = VESSEL_ARMS + ('ac',)
    assert all(i in excl for c in pool['c'].values() for i in c) and not any(i in excl for c in pool['a'].values() for i in c)

    ck = torch.load(a.model, map_location=dev, weights_only=False)
    model = build(ck['args']['model']).to(dev); model.load_state_dict(ck['model']); model.eval()
    targs = ck['args']
    assert targs.get('fold', a.fold) == a.fold, 'model trained on another fold'
    if dose:
        assert abs(targs.get('vessel_frac', 1.0) - a.dose_frac) < 1e-9, 'model trained with another vessel_frac'

    def infer(dB):
        ss, ee = [], []
        with torch.no_grad():
            for i in range(0, dB.shape[0], a.chunk):
                s, e = predict(model, dB[i:i + a.chunk]); ss.append(s.float().cpu()); ee.append(e.float().cpu())
        return torch.cat(ss).numpy(), torch.cat(ee).numpy()

    meta = dict(fold=a.fold, model=a.model, train_args=targs, size='full' if targs.get('fixed', 0) >= 1200000 and
                targs.get('steps', 0) >= 18750 else 'reduced', per_vessel=a.per_vessel, seed=a.seed)
    if dose:
        meta.update(dose_frac=a.dose_frac, dose_seed=dseed, train_hulls=sorted(pool['a']), n_train_vessels=len(pool['a']),
                    n_trained_clips=int(sum(len(c) for c in pool['a'].values())),
                    b_retained=sorted(h for h in b_clip if h in pool['a']))
    # sanity gate: recipe-B2 validation windows from TRAINED clips only (val_B2's construction: make_val.py B2 seed 106)
    Gg = Generator(a.prep, 'B2', 'val', dev, seed=106)
    apply_holdout(Gg, excl)
    ps, ys = [], []
    for i in range(0, a.gate_n, 4096):
        q = Gg.batch(min(4096, a.gate_n - i)); p, _ = infer(q['dB']); ps.append(p); ys.append(q['share'].cpu().numpy())
    meta['gate_rmse_trained_clips'] = float(np.sqrt(np.mean((np.concatenate(ps) - np.concatenate(ys)) ** 2)))
    del Gg
    vb = os.path.join(os.path.dirname(a.prep), 'val_B2.npz')
    if os.path.exists(vb):
        v = np.load(vb); n = min(8192, len(v['share']))
        p, _ = infer(torch.tensor(v['dB'][:n], device=dev))
        meta['val_B2_rmse_all_clips'] = float(np.sqrt(np.mean((p - v['share'][:n]) ** 2)))
    tol = GATE_TOL[meta['size']]
    meta['gate_threshold'] = G3_SINGLE * (1 + tol); meta['gate_pass'] = bool(meta['gate_rmse_trained_clips'] <= meta['gate_threshold'])
    print('fold %d gate (%s): RMSE %.4f on trained-clip B2 windows, threshold %.4f -> %s; val_B2 (all clips) %s' % (
        a.fold, meta['size'], meta['gate_rmse_trained_clips'], meta['gate_threshold'], 'PASS' if meta['gate_pass'] else 'FAIL',
        meta.get('val_B2_rmse_all_clips')), flush=True)

    rec = {k: [] for k in ('cond', 'arm', 'hull', 'clip', 'share', 'pred', 'ev', 'snr', 'station', 'win')}
    for ci, cond in enumerate(a.conditions):
        G = Generator(a.prep, 'B2ma', 'val', dev, seed=a.seed + 100 * a.fold + ci)
        rng = np.random.default_rng(a.seed + 100 * a.fold + ci)
        N = a.per_vessel * len(pool['c'])
        if dose:                               # one random stream per arm: arms other than 'a' identical across dose models
            rs = {k: np.random.default_rng([a.seed, a.fold, ci, j]) for j, k in enumerate(('c', 'a', 'b', 'bs', 'ac'))}
        else:
            rs = {k: rng for k in ('c', 'a', 'b', 'bs')}
        hv = {'c': cycle(rs['c'], sorted(pool['c']), N), 'a': cycle(rs['a'], sorted(pool['a']), N), 'b': cycle(rs['b'], sorted(b_clip), N)}
        cl = {'c': np.array([rs['c'].choice(pool['c'][h]) for h in hv['c']]), 'a': np.array([rs['a'].choice(pool['a'][h]) for h in hv['a']]),
              'b': np.array([b_clip[h] for h in hv['b']]),
              'bs': np.array([rs['bs'].choice([i for i in clips_of[h] if i not in fold_excl]) for h in hv['b']])}
        hv['bs'] = hv['b']
        if dose:
            hv['ac'] = cycle(rs['ac'], sorted(pool['ac']), N); cl['ac'] = np.array([rs['ac'].choice(pool['ac'][h]) for h in hv['ac']])
        piece = cond == 'uncounted'
        arms = {k: (cl[k], piece) for k in arms_v}
        if cond == 'clean':
            arms.update(E=(None, False), N=(None, True))
        for i0 in range(0, N, a.chunk):
            sl = slice(i0, min(N, i0 + a.chunk)); B = sl.stop - sl.start
            W, station = build_windows(G, {k: (None if c is None else torch.tensor(c[sl], device=dev).long(), p)
                                           for k, (c, p) in arms.items()}, B)
            st = station.cpu().numpy()
            for k, (c, p) in arms.items():
                pr, ev = infer(W[k]['dB'])
                rec['cond'].append(np.full(B, ci)); rec['arm'].append(np.full(B, k, dtype='<U2'))
                rec['hull'].append(np.full(B, 'none', dtype='<U4') if c is None else np.asarray(hv[k][sl], dtype='<U4'))
                rec['clip'].append(np.full(B, -1) if c is None else c[sl]); rec['share'].append(W[k]['share'].cpu().numpy())
                rec['pred'].append(pr); rec['ev'].append(ev); rec['snr'].append(W[k]['snr'].cpu().numpy())
                rec['station'].append(st); rec['win'].append(np.arange(sl.start, sl.stop) + ci * 10 ** 7)
        print('fold %d %s: %d windows x %d arms (%.1f min)' % (a.fold, cond, N, len(arms), (time.time() - t0) / 60), flush=True)
    R = {k: np.concatenate(v) for k, v in rec.items()}
    # matched-share check: in every window all vessel arms carry the same true share (or 0 if the clip hit no observed cell)
    for ci in range(len(a.conditions)):
        ref = None
        for k in arms_v:
            m = (R['cond'] == ci) & (R['arm'] == k)
            o = np.argsort(R['win'][m]); sh = R['share'][m][o]
            if ref is None: ref = sh; continue
            both = (sh > 0) & (ref > 0)
            assert np.allclose(sh[both], ref[both], atol=1e-4), f'share not matched across arms ({k})'
    meta['conditions'] = list(a.conditions); meta['minutes'] = (time.time() - t0) / 60
    np.savez_compressed(a.out, meta=json.dumps(meta), **R)
    print('wrote', a.out, '%.1f min' % meta['minutes'])


# ------------------------------------------------------------------ statistics
def ci95(x):
    x = x[np.isfinite(x)]
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))] if len(x) else [None, None]


class Clusters:
    """One multinomial resample of ALL hulls per replicate, shared by every arm (hulls recur across folds and arms)."""
    def __init__(self, hulls, nboot, seed):
        self.u = np.unique(hulls); rng = np.random.default_rng(seed)
        self.W = rng.multinomial(len(self.u), np.full(len(self.u), 1.0 / len(self.u)), size=nboot).astype(float)

    def sums(self, hull, x, m):
        k = np.searchsorted(self.u, hull[m])
        return np.bincount(k, weights=x[m], minlength=len(self.u)), np.bincount(k, minlength=len(self.u)).astype(float)

    def mean(self, hull, x, m):
        s, n = self.sums(hull, x, m)
        with np.errstate(invalid='ignore', divide='ignore'):
            return (s.sum() / n.sum() if n.sum() else np.nan), self.W @ s / (self.W @ n)


def wauc(x, pos, w=None):
    """AUC that x is larger for pos than for ~pos, with optional per-row weights."""
    w = np.ones(len(x)) if w is None else w
    o = np.argsort(x, kind='mergesort'); xs, ps, ws = x[o], pos[o], w[o]
    _, inv = np.unique(xs, return_inverse=True)
    wp = np.bincount(inv, weights=ws * ps); wn = np.bincount(inv, weights=ws * (~ps))
    below_n = np.cumsum(wn) - wn
    tot = wp.sum() * wn.sum()
    return float((wp * (below_n + 0.5 * wn)).sum() / tot) if tot > 0 else np.nan


def spectra(prep):
    z = np.load(prep); lib, L = z['lib'], z['lib_len']
    S = np.zeros((len(L), 25))
    for i in range(len(L)):
        x = 10 * np.log10(np.clip(lib[i, :L[i]], 1e-30, None)); m = np.median(x, 0); S[i] = m - m.mean()
    return S


def analyse_one(R, cond, clusters, flagged, S, folds, include_flagged=False, nboot=2000):
    m0 = R['cond'] == cond
    ok = m0 & (R['share'] > 0) | m0 & np.isin(R['arm'], ('E', 'N'))
    if not include_flagged:
        ok &= ~np.isin(R['clip'], flagged)
    det = (R['ev'] > 0.5).astype(float)
    bins = np.digitize(R['share'], EDGES) - 1
    arm = lambda k: ok & (R['arm'] == k)
    nb = len(EDGES) - 1
    out = dict(bins=[f'{EDGES[i]:.3g}-{EDGES[i + 1]:.3g}' for i in range(nb)])
    det_a_bin = [clusters.mean(R['hull'], det, arm('a') & (bins == b))[0] for b in range(nb)]
    band = [b for b in range(nb) if np.isfinite(det_a_bin[b]) and 0.10 <= det_a_bin[b] <= 0.90] or list(range(nb))
    inb = np.isin(bins, band)
    D = {k: clusters.mean(R['hull'], det, arm(k) & inb) for k in VESSEL_ARMS}
    diff = lambda x, y: (float(D[x][0] - D[y][0]), ci95(D[x][1] - D[y][1]))
    delta, dci = diff('a', 'c')
    if delta >= 0.10 and dci[0] > 0: decision = 'thesis supported'
    elif (abs(delta) <= 0.05 and dci[1] < 0.10) or (delta <= -0.10 and dci[1] < 0): decision = 'thesis rejected'
    else: decision = 'inconclusive'
    out['primary'] = dict(band_bins=[out['bins'][b] for b in band], det_a=float(D['a'][0]), det_c=float(D['c'][0]),
                          delta_a_minus_c=delta, ci95=dci, decision=decision,
                          n_windows=dict(a=int((arm('a') & inb).sum()), c=int((arm('c') & inb).sum())),
                          n_vessels=dict(a=int(len(np.unique(R['hull'][arm('a')]))), c=int(len(np.unique(R['hull'][arm('c')])))))
    bc, bc_ci = diff('b', 'c'); ab, ab_ci = diff('a', 'b'); bsb, bsb_ci = diff('bs', 'b')
    if abs(bc) <= 0.05 and ab >= 0.10: mem = 'memorisation of recordings supported'
    elif abs(ab) <= 0.05 and bc >= 0.10: mem = 'within-vessel generalisation supported'
    else: mem = 'neither pattern'
    out['recordings_vs_vessels'] = dict(det_b=float(D['b'][0]), det_bs=float(D['bs'][0]), b_minus_c=bc, b_minus_c_ci95=bc_ci,
                                        a_minus_b=ab, a_minus_b_ci95=ab_ci, bs_minus_b_same_vessels=bsb, bs_minus_b_ci95=bsb_ci,
                                        reading=mem)
    allw = {k: clusters.mean(R['hull'], det, arm(k)) for k in VESSEL_ARMS}
    out['all_windows_det'] = {k: float(v[0]) for k, v in allw.items()}
    out['all_windows_delta_a_minus_c'] = dict(delta=float(allw['a'][0] - allw['c'][0]), ci95=ci95(allw['a'][1] - allw['c'][1]))
    rows = []
    for b in range(nb):
        row = dict(bin=out['bins'][b])
        for k in VESSEL_ARMS:
            m = arm(k) & (bins == b)
            if not m.any(): continue
            d_, dB_ = clusters.mean(R['hull'], det, m)
            e_, eB_ = clusters.mean(R['hull'], (R['pred'] - R['share']) ** 2, m)
            p_, pB_ = clusters.mean(R['hull'], R['pred'], m); t_, tB_ = clusters.mean(R['hull'], R['share'], m)
            row[k] = dict(n=int(m.sum()), det=float(d_), det_ci95=ci95(dB_), rmse=float(np.sqrt(e_)), rmse_ci95=ci95(np.sqrt(eB_)),
                          pred_over_true=float(p_ / t_), pred_over_true_ci95=ci95(pB_ / tB_))
        rows.append(row)
    out['by_share_bin'] = rows
    eA = clusters.mean(R['hull'], (R['pred'] - R['share']) ** 2, arm('a') & inb)
    eC = clusters.mean(R['hull'], (R['pred'] - R['share']) ** 2, arm('c') & inb)
    eB = clusters.mean(R['hull'], (R['pred'] - R['share']) ** 2, arm('b') & inb)
    out['rmse_band'] = dict(a=float(np.sqrt(eA[0])), b=float(np.sqrt(eB[0])), c=float(np.sqrt(eC[0])),
                            ratio_c_over_a=float(np.sqrt(eC[0] / eA[0])), ratio_c_over_a_ci95=ci95(np.sqrt(eC[1] / eA[1])),
                            ratio_b_over_a=float(np.sqrt(eB[0] / eA[0])), ratio_b_over_a_ci95=ci95(np.sqrt(eB[1] / eA[1])))
    srows = []
    for j in range(len(SNR_EDGES) - 1):
        row = dict(snr_bin=f'{SNR_EDGES[j]:g}..{SNR_EDGES[j + 1]:g} dB')
        for k in ('a', 'b', 'c'):
            m = arm(k) & (R['snr'] >= SNR_EDGES[j]) & (R['snr'] < SNR_EDGES[j + 1])
            if m.any():
                d_, dB_ = clusters.mean(R['hull'], det, m); row[k] = dict(n=int(m.sum()), det=float(d_), det_ci95=ci95(dB_))
        srows.append(row)
    out['by_peak_band_snr'] = srows
    # false alarms: cluster = station
    fa = {}
    for k in ('E', 'N'):
        m = arm(k)
        if not m.any(): continue
        st = R['station'][m]; us = np.unique(st); x = det[m]
        rng = np.random.default_rng(7); Ws = rng.multinomial(len(us), np.full(len(us), 1 / len(us)), size=nboot).astype(float)
        kk = np.searchsorted(us, st); s = np.bincount(kk, weights=x, minlength=len(us)); n = np.bincount(kk, minlength=len(us))
        fa[k] = dict(rate=float(x.mean()), ci95_station_cluster=ci95(Ws @ s / (Ws @ n)), n=int(m.sum()),
                     mean_pred_share=float(R['pred'][m].mean()), p99_pred_share=float(np.percentile(R['pred'][m], 99)),
                     by_station={int(u): float(x[st == u].mean()) for u in us},
                     auc_c_vs_this=wauc(np.concatenate([R['ev'][arm('c')], R['ev'][m]]),
                                        np.r_[np.ones(arm('c').sum(), bool), np.zeros(m.sum(), bool)]),
                     auc_a_vs_this=wauc(np.concatenate([R['ev'][arm('a')], R['ev'][m]]),
                                        np.r_[np.ones(arm('a').sum(), bool), np.zeros(m.sum(), bool)]))
    out['false_alarm'] = fa
    # mechanism: rms dB distance of each unheard clip (c, b) to the nearest clip in its fold's training library;
    # AUC that refused windows (evidence < .5 at share >= .1) have larger distance than detected ones; hull-cluster CI
    mech = {}
    for k in ('c', 'b', 'cb'):
        m = (arm('c') | arm('b') if k == 'cb' else arm(k)) & (R['share'] >= 0.1)
        if not m.any(): continue
        dist = R['dist'][m]; refused = det[m] < 0.5; h = R['hull'][m]
        kk = np.searchsorted(clusters.u, h)
        reps = np.array([wauc(dist, refused, clusters.W[r][kk]) for r in range(len(clusters.W))])
        mech[k] = dict(auc_dist_refused_gt_detected=wauc(dist, refused), ci95=ci95(reps), n=int(m.sum()),
                       refused_rate=float(refused.mean()), median_dist_refused=float(np.median(dist[refused])) if refused.any() else None,
                       median_dist_detected=float(np.median(dist[~refused])) if (~refused).any() else None)
    out['mechanism_nearest_training_clip'] = mech
    return out


def cmd_analyse(a):
    parts, metas = [], []
    for p in a.windows:
        z = np.load(p, allow_pickle=False); meta = json.loads(str(z['meta'])); metas.append(meta)
        parts.append({k: z[k] for k in z.files if k != 'meta'} | {'fold': np.full(len(z['arm']), meta['fold'])})
    F = json.load(open(a.folds)); S = spectra(a.prep); flagged = np.array(F['ais_flagged_clip_idx'])
    # nearest-training-clip distance per (fold, clip)
    for P, meta in zip(parts, metas):
        fd = F['folds'][meta['fold']]
        z = np.load(a.prep); kind = z['lib_kind']
        train_clips = np.array([i for i in np.nonzero(kind == 0)[0] if i not in set(fd['exclude_clip_idx'])])
        D = np.sqrt(((S[:, None, :] - S[None, train_clips, :]) ** 2).mean(2))            # (525, n_train)
        D[train_clips, np.arange(len(train_clips))] = np.inf                                # trained clips: distance to others
        P['dist'] = np.where(P['clip'] >= 0, D.min(1)[np.clip(P['clip'], 0, None)], np.nan)
    gate = [dict(fold=m['fold'], size=m['size'], gate_rmse=m['gate_rmse_trained_clips'], threshold=m['gate_threshold'],
                 passed=m['gate_pass'], val_B2_all_clips=m.get('val_B2_rmse_all_clips')) for m in metas]
    use = [i for i, m in enumerate(metas) if m['gate_pass'] or a.ignore_gate]
    res = dict(gate=gate, folds_used=[metas[i]['fold'] for i in use], conditions=metas[0]['conditions'])
    if len(use) == 0:
        res['error'] = 'no fold passed the gate'
    else:
        R = {k: np.concatenate([parts[i][k] for i in use]) for k in parts[0]}
        R['hull'] = R['hull'].astype('<U4')
        # one cluster per hull, pooled across folds and arms
        cl = Clusters(R['hull'][np.isin(R['arm'], VESSEL_ARMS)], a.boot, a.seed)
        for ci, cond in enumerate(res['conditions']):
            res[cond] = analyse_one(R, ci, cl, flagged, S, F, nboot=a.boot)
            res[cond]['sensitivity_ais_flagged_included'] = {
                k: v for k, v in analyse_one(R, ci, cl, flagged, S, F, include_flagged=True, nboot=a.boot).items()
                if k in ('primary', 'recordings_vs_vessels')}
            p = res[cond]['primary']; q = res[cond]['recordings_vs_vessels']
            print(f"[{cond}] folds {res['folds_used']} band {p['band_bins']}: det a {p['det_a']:.3f} c {p['det_c']:.3f} "
                  f"delta {p['delta_a_minus_c']:+.3f} CI {p['ci95'][0]:+.3f}..{p['ci95'][1]:+.3f} -> {p['decision']} | "
                  f"b {q['det_b']:.3f} ({q['reading']})", flush=True)
        if len(use) > 1 and not a.no_per_fold:
            res['per_fold'] = {}
            for i in use:
                Ri = {k: v.astype('<U4') if k == 'hull' else v for k, v in parts[i].items()}
                ci_ = Clusters(Ri['hull'][np.isin(Ri['arm'], VESSEL_ARMS)], 500, a.seed)
                r = analyse_one(Ri, 0, ci_, flagged, S, F, nboot=500)
                res['per_fold'][metas[i]['fold']] = dict(primary=r['primary'], recordings_vs_vessels=r['recordings_vs_vessels'])
    json.dump(res, open(a.out, 'w'), indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    print('wrote', a.out)


SHARED = ('c', 'b', 'bs', 'ac', 'E', 'N')


def compare_shared(P, M):
    """Per model vs the 100% file: are the shared arms identical? (clips exact; shares equal incl. NaN; input hashes if stored)."""
    rep = {}
    for f in sorted(P, reverse=True):
        r = dict(identical=True)
        for k in SHARED:
            m0, m1 = (P[1.0]['arm'] == k) & (P[1.0]['cond'] == 0), (P[f]['arm'] == k) & (P[f]['cond'] == 0)
            s0, s1 = P[1.0]['share'][m0], P[f]['share'][m1]
            same_clip = np.array_equal(P[1.0]['clip'][m0], P[f]['clip'][m1])
            same_share = s0.shape == s1.shape and np.array_equal(s0, s1, equal_nan=True)
            h0, h1 = M[1.0].get('input_sha', {}).get(k), M[f].get('input_sha', {}).get(k)
            same_in = h0 is None or h1 is None or h0 == h1
            r[k] = dict(n=int(m1.sum()), clip=same_clip, share=same_share, inputs=same_in,
                        nan_share=int(np.isnan(s1).sum()), max_abs_share_diff=float(np.nanmax(np.abs(s0 - s1))) if s0.shape == s1.shape and len(s0) else None)
            r['identical'] &= same_clip and same_share and same_in
        rep[str(int(round(100 * f)))] = r
    return rep


def cmd_dose_build(a):
    """Dose windows in ONE pass: shared arms (c, b, bs, ac, E, N) are rendered once and every model scores the same tensors;
    each model's own arm a is rendered in the same pass (same backgrounds, levels and rendering numbers). Writes one window file
    per model in cmd_build's format, with sha256 of every shared arm's input tensors (checked by `dose`)."""
    import hashlib
    t0 = time.time(); dev = a.device
    F = json.load(open(a.folds)); fd = F['folds'][a.fold]
    z = np.load(a.prep); hull = z['lib_hull']; kind = z['lib_kind']
    fold_excl = set(fd['exclude_clip_idx'])
    clips_of = {h: [int(i) for i in np.nonzero((hull == h) & (kind == 0))[0]] for h in F['class_of_hull']}
    sets, dseed, _ = dose_sets(F, a.fold)
    b_clip = dict(zip(fd['b_hulls'], fd['b_clip_idx']))
    pool_c = {h: clips_of[h] for h in fd['c_hulls']}
    pool_ac = {h: [i for i in clips_of[h] if i not in fold_excl] for h in sets[0.25]}
    models, metas = {}, {}
    for f, path in zip(a.fracs, a.models):
        ck = torch.load(path, map_location=dev, weights_only=False); targs = ck['args']
        assert targs.get('fold', a.fold) == a.fold and abs(targs.get('vessel_frac', 1.0) - f) < 1e-9, f'{path}: wrong fold/vessel_frac'
        m = build(targs['model']).to(dev); m.load_state_dict(ck['model']); m.eval()
        excl = set(exclude_ids_dose(a.folds, a.prep, a.fold, f)) if f < 1.0 else set(fold_excl)
        pa = {h: [i for i in clips_of[h] if i not in excl] for h in sets[f]}
        assert not any(i in excl for c in list(pa.values()) + list(pool_ac.values()) for i in c)
        models[f] = (m, excl, pa)
        metas[f] = dict(fold=a.fold, model=path, train_args=targs, size='full' if targs.get('fixed', 0) >= 1200000 and
                        targs.get('steps', 0) >= 18750 else 'reduced', per_vessel=a.per_vessel, seed=a.seed, dose_frac=f,
                        dose_seed=dseed, train_hulls=sorted(pa), n_train_vessels=len(pa),
                        n_trained_clips=int(sum(len(c) for c in pa.values())), b_retained=sorted(h for h in b_clip if h in pa),
                        conditions=['clean'], one_pass=True)

    def infer(model, dB):
        ss, ee = [], []
        with torch.no_grad():
            for i in range(0, dB.shape[0], a.chunk):
                s, e = predict(model, dB[i:i + a.chunk]); ss.append(s.float().cpu()); ee.append(e.float().cpu())
        return torch.cat(ss).numpy(), torch.cat(ee).numpy()

    for f, (m, excl, pa) in models.items():         # gate per model: that model's trained clips only
        Gg = Generator(a.prep, 'B2', 'val', dev, seed=106); apply_holdout(Gg, excl)
        ps, ys = [], []
        for i in range(0, a.gate_n, 4096):
            q = Gg.batch(min(4096, a.gate_n - i)); p, _ = infer(m, q['dB']); ps.append(p); ys.append(q['share'].cpu().numpy())
        g = float(np.sqrt(np.mean((np.concatenate(ps) - np.concatenate(ys)) ** 2))); del Gg
        thr = G3_SINGLE * (1 + GATE_TOL[metas[f]['size']])
        metas[f].update(gate_rmse_trained_clips=g, gate_threshold=thr, gate_pass=bool(g <= thr))
        print('dose %d%%: gate RMSE %.4f (threshold %.4f) -> %s' % (round(100 * f), g, thr, 'PASS' if g <= thr else 'FAIL'), flush=True)

    G = Generator(a.prep, 'B2ma', 'val', dev, seed=a.seed + 100 * a.fold)
    N = a.per_vessel * len(pool_c)
    rs = {k: np.random.default_rng([a.seed, a.fold, 0, j]) for j, k in enumerate(('c', 'b', 'bs', 'ac'))}
    hv = {'c': cycle(rs['c'], sorted(pool_c), N), 'b': cycle(rs['b'], sorted(b_clip), N), 'ac': cycle(rs['ac'], sorted(pool_ac), N)}
    cl = {'c': np.array([rs['c'].choice(pool_c[h]) for h in hv['c']]), 'b': np.array([b_clip[h] for h in hv['b']]),
          'bs': np.array([rs['bs'].choice([i for i in clips_of[h] if i not in fold_excl]) for h in hv['b']]),
          'ac': np.array([rs['ac'].choice(pool_ac[h]) for h in hv['ac']])}
    hv['bs'] = hv['b']
    for f, (m, excl, pa) in models.items():
        r = np.random.default_rng([a.seed, a.fold, 0, 10 + int(round(100 * f))])
        hv[f'a{f}'] = cycle(r, sorted(pa), N); cl[f'a{f}'] = np.array([r.choice(pa[h]) for h in hv[f'a{f}']])
    arms = {k: (cl[k], False) for k in ('c', 'b', 'bs', 'ac')}
    arms.update(E=(None, False), N=(None, True))
    arms.update({f'a{f}': (cl[f'a{f}'], False) for f in models})
    rec = {f: {k: [] for k in ('cond', 'arm', 'hull', 'clip', 'share', 'pred', 'ev', 'snr', 'station', 'win')} for f in models}
    hs = {k: hashlib.sha256() for k in SHARED}
    t_last = time.time()
    for i0 in range(0, N, a.chunk):
        sl = slice(i0, min(N, i0 + a.chunk)); B = sl.stop - sl.start
        if time.time() - t_last > 120:
            print('dose_build: %d / %d windows scored (%.1f min)' % (i0, N, (time.time() - t0) / 60), flush=True); t_last = time.time()
        W, station = build_windows(G, {k: (None if c is None else torch.tensor(c[sl], device=dev).long(), p)
                                       for k, (c, p) in arms.items()}, B)
        st = station.cpu().numpy()
        for k in SHARED: hs[k].update(np.ascontiguousarray(W[k]['dB'].cpu().numpy()).tobytes())
        for f, (m, excl, pa) in models.items():
            for k in SHARED + (f'a{f}',):
                pr, ev = infer(m, W[k]['dB']); c = arms[k][0]; name = 'a' if k.startswith('a') and k != 'ac' else k
                R = rec[f]
                R['cond'].append(np.zeros(B, int)); R['arm'].append(np.full(B, name, dtype='<U2'))
                R['hull'].append(np.full(B, 'none', dtype='<U4') if c is None else np.asarray(hv[k][sl], dtype='<U4'))
                R['clip'].append(np.full(B, -1) if c is None else c[sl]); R['share'].append(W[k]['share'].cpu().numpy())
                R['pred'].append(pr); R['ev'].append(ev); R['snr'].append(W[k]['snr'].cpu().numpy())
                R['station'].append(st); R['win'].append(np.arange(sl.start, sl.stop))
    for f in models:
        R = {k: np.concatenate(v) for k, v in rec[f].items()}
        metas[f].update(input_sha={k: hs[k].hexdigest() for k in SHARED}, minutes=(time.time() - t0) / 60,
                        nan_share_windows=int(np.isnan(R['share']).sum()))
        out = f'{a.out_prefix}_{int(round(100 * f))}.npz'
        np.savez_compressed(out, meta=json.dumps(metas[f]), **R)
        print('wrote', out, flush=True)
    print('dose_build: %d windows x %d arms, %d models, %.1f min' % (N, len(arms), len(models), (time.time() - t0) / 60))


def cmd_dose(a):
    """Dose-response analysis (PREREGISTRATION_DOSE.md sections 4-6) over window files built with --dose_frac."""
    M, P = {}, {}
    for p in a.windows:
        z = np.load(p, allow_pickle=False); meta = json.loads(str(z['meta'])); f = float(meta['dose_frac'])
        M[f] = meta; P[f] = {k: z[k] for k in z.files if k != 'meta'}
    fr = sorted(M, reverse=True)
    assert 1.0 in M, 'the 100% (F0) window file is required'
    F = json.load(open(a.folds)); flagged = np.array(F['ais_flagged_clip_idx'])
    rep = compare_shared(P, M)
    print('shared arms identical across models:', {m: r['identical'] for m, r in rep.items()}, flush=True)
    assert all(r['identical'] for r in rep.values()), 'shared arms differ between dose models (run dose_build: one pass)'
    allh = np.concatenate([P[f]['hull'][(P[f]['hull'] != 'none')] for f in fr]).astype('<U4')
    cl = Clusters(allh, a.boot, a.seed)
    bins_of = lambda R: np.digitize(R['share'], EDGES) - 1
    nb = len(EDGES) - 1; names = [f'{EDGES[i]:.3g}-{EDGES[i + 1]:.3g}' for i in range(nb)]

    def sel(R, k, extra=None):
        m = (R['cond'] == 0) & (R['arm'] == k) & (R['share'] > 0) & ~np.isin(R['clip'], flagged)
        return m if extra is None else m & extra

    R1 = P[1.0]; det1 = (R1['ev'] > 0.5).astype(float); b1 = bins_of(R1)
    da = [cl.mean(R1['hull'].astype('<U4'), det1, sel(R1, 'a', b1 == b))[0] for b in range(nb)]
    band = [b for b in range(nb) if np.isfinite(da[b]) and 0.10 <= da[b] <= 0.90] or list(range(nb))
    out = dict(band_bins=[names[b] for b in band], models={}, gate={})
    boot = {}
    for f in fr:
        R = P[f]; h = R['hull'].astype('<U4'); det = (R['ev'] > 0.5).astype(float); bi = bins_of(R); inb = np.isin(bi, band)
        se = (R['pred'] - R['share']) ** 2
        bret = np.isin(h, M[f].get('b_retained', []))
        r = dict(n_train_vessels=M[f]['n_train_vessels'], n_trained_clips=M[f]['n_trained_clips'],
                 gate_rmse=M[f]['gate_rmse_trained_clips'], gate_threshold=M[f]['gate_threshold'], gate_pass=M[f]['gate_pass'])
        for key, arm, extra in (('det_c', 'c', inb), ('det_c_all', 'c', None), ('det_a', 'a', inb), ('det_ac', 'ac', inb),
                                ('det_b_retained', 'b', inb & bret), ('det_bs_retained', 'bs', inb & bret)):
            v, vb = cl.mean(h, det, sel(R, arm, extra)); r[key] = float(v); r[key + '_ci95'] = ci95(vb); boot[(f, key)] = vb
        for key, extra in (('rmse_c', inb), ('rmse_c_all', None)):
            v, vb = cl.mean(h, se, sel(R, 'c', extra)); r[key] = float(np.sqrt(v)); r[key + '_ci95'] = ci95(np.sqrt(vb))
        r['a_minus_c'] = r['det_a'] - r['det_c']; r['a_minus_c_ci95'] = ci95(boot[(f, 'det_a')] - boot[(f, 'det_c')])
        r['ac_minus_c'] = r['det_ac'] - r['det_c']; r['ac_minus_c_ci95'] = ci95(boot[(f, 'det_ac')] - boot[(f, 'det_c')])
        r['det_c_by_bin'] = {names[b]: float(cl.mean(h, det, sel(R, 'c', bi == b))[0]) for b in range(nb)}
        for k in ('E', 'N'):
            m = (R['cond'] == 0) & (R['arm'] == k); r[f'false_alarm_{k}'] = float(det[m].mean()) if m.any() else None
        out['models'][str(int(round(100 * f)))] = r
    if {1.0, 0.25} <= set(M):
        d = out['models']; c100, c25 = d['100']['det_c'], d['25']['det_c']
        D = c100 - c25; Dci = ci95(boot[(1.0, 'det_c')] - boot[(0.25, 'det_c')])
        out['contrast'] = dict(det_c_100_minus_25=D, ci95=Dci,
                               det_c_100_minus_25_all_windows=d['100']['det_c_all'] - d['25']['det_c_all'],
                               ci95_all_windows=ci95(boot[(1.0, 'det_c_all')] - boot[(0.25, 'det_c_all')]))
        mid_ok = None
        if 0.5 in M:
            c50 = d['50']['det_c']; line = 0.5 * (c100 + c25)
            mid_ok = bool(min(c100, c25) <= c50 <= max(c100, c25) or abs(c50 - line) <= 0.03)
            out['contrast'].update(det_c_100_minus_50=c100 - c50, ci95_100_minus_50=ci95(boot[(1.0, 'det_c')] - boot[(0.5, 'det_c')]),
                                   det_c_50_minus_25=c50 - c25, ci95_50_minus_25=ci95(boot[(0.5, 'det_c')] - boot[(0.25, 'det_c')]),
                                   line_at_50=line, det_c_50_on_or_between=mid_ok)
        gates_ok = all(M[f]['gate_pass'] for f in M)
        if not gates_ok: decision = 'no decision: a dose model failed the gate'
        elif D >= 0.05 and Dci[0] > 0 and mid_ok: decision = 'dose-response supported'
        elif abs(D) <= 0.03 and Dci[0] > -0.05 and Dci[1] < 0.05: decision = 'dose-response not supported'
        else: decision = 'inconclusive'
        out['decision'] = decision
    json.dump(out, open(a.out, 'w'), indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    print(json.dumps(dict(band=out['band_bins'], decision=out.get('decision'), contrast=out.get('contrast'),
                          models={k: {x: (round(v, 4) if isinstance(v, float) else v) for x, v in r.items()
                                      if x in ('n_train_vessels', 'n_trained_clips', 'gate_rmse', 'gate_pass', 'det_c', 'det_c_ci95',
                                               'det_c_all', 'det_a', 'det_ac', 'a_minus_c', 'rmse_c', 'false_alarm_E', 'false_alarm_N')}
                                  for k, r in out['models'].items()}), indent=1, default=str))


def cmd_dose_check(a):
    """Diagnose existing dose window files: which shared arms differ, and how (clip ids, shares, NaN shares)."""
    M, P = {}, {}
    for p in a.windows:
        z = np.load(p, allow_pickle=False); meta = json.loads(str(z['meta'])); f = float(meta['dose_frac'])
        M[f] = meta; P[f] = {k: z[k] for k in z.files if k != 'meta'}
    rep = compare_shared(P, M); print(json.dumps(rep, indent=1)); json.dump(rep, open(a.out, 'w'), indent=1)


def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest='cmd', required=True)
    for name in ('build', 'analyse', 'dose', 'dose_build', 'dose_check'):
        s = sp.add_parser(name)
        s.add_argument('--prep', default=os.path.join(HERE, 'data', 'prep.npz'))
        s.add_argument('--folds', default=os.path.join(HERE, 'data', 'folds.json'))
        s.add_argument('--out', required=(name != 'dose_build')); s.add_argument('--seed', type=int, default=20261210)
    b = sp.choices['build']
    b.add_argument('--fold', type=int, required=True); b.add_argument('--model', required=True)
    b.add_argument('--per_vessel', type=int, default=400); b.add_argument('--conditions', nargs='+', default=['clean', 'uncounted'])
    b.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    b.add_argument('--chunk', type=int, default=2048); b.add_argument('--gate_n', type=int, default=8192)
    b.add_argument('--dose_frac', type=float, default=None, help='dose-response build: the model\'s vessel_frac (1.0/0.5/0.25)')
    s = sp.choices['analyse']
    s.add_argument('--windows', nargs='+', required=True); s.add_argument('--boot', type=int, default=2000)
    s.add_argument('--ignore_gate', action='store_true'); s.add_argument('--no_per_fold', action='store_true')
    d = sp.choices['dose']
    d.add_argument('--windows', nargs='+', required=True); d.add_argument('--boot', type=int, default=2000)
    e = sp.choices['dose_build']
    e.add_argument('--fold', type=int, default=0); e.add_argument('--models', nargs='+', required=True)
    e.add_argument('--fracs', nargs='+', type=float, required=True); e.add_argument('--out_prefix', required=True)
    e.add_argument('--per_vessel', type=int, default=1000); e.add_argument('--chunk', type=int, default=2048)
    e.add_argument('--gate_n', type=int, default=8192)
    e.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    k = sp.choices['dose_check']; k.add_argument('--windows', nargs='+', required=True)
    a = ap.parse_args()
    {'build': cmd_build, 'analyse': cmd_analyse, 'dose': cmd_dose, 'dose_build': cmd_dose_build, 'dose_check': cmd_dose_check}[a.cmd](a)


if __name__ == '__main__':
    main()
