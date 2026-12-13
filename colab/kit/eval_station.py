"""Leave-station-out evaluation (PREREGISTRATION_STATION.md).

gate  : one model's RMSE on 8,192 val_B2-style windows (recipe B2, validation split, seed 106) from the stations it trained on.
group : build one group's evaluation windows ONCE (recipe B2, validation blocks of the group's stations only, all clips) and score
        every given model on the same tensors (fp32, flip-TTA). Saves per-window arrays (+ background recorder and start minute
        for day clusters). The Fish Hoek group also gets Sea Point control windows.
pool  : pre-registered analysis over the group files (+ optional final-pass files for the seed-noise check) and the gates.

Usage:
  python eval_station.py gate  --model runs/S0/model.pt --name R --out gate_R.json
  python eval_station.py group --group durban --models R=runs/S0/model.pt S_durban=runs/S6/model.pt --out station_durban.npz
  python eval_station.py pool  --groups station_*.npz --final final_*.npz --gates gate_*.json --out results_station.json
"""
import sys, os, json, time, argparse, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from gen import Generator
from model import build, predict

# order = training order (largest evidence first); train_exclude = stations never drawn in S_g's training; eval = scored stations
GROUPS = {
    'richards_bay': dict(train_exclude=['01_Richards_Bay'], eval=['01_Richards_Bay']),
    'st_croix_bird': dict(train_exclude=['04_Bird_Island', '05_St_Croix_Island'], eval=['04_Bird_Island', '05_St_Croix_Island']),
    'st_francis': dict(train_exclude=['07_St_Francis'], eval=['07_St_Francis']),
    'saldanha': dict(train_exclude=['13_Saldhana_Bay'], eval=['13_Saldhana_Bay']),
    'fish_hoek': dict(train_exclude=['09_Fish_Hoek', '10_Sea_Point'], eval=['09_Fish_Hoek'], control=['10_Sea_Point']),
    'durban': dict(train_exclude=['02_Durban'], eval=['02_Durban']),
}
G3_SINGLE, GATE_TOL = 0.0183, 0.30            # reduced size: <= 0.0183 x 1.3 (PREREGISTRATION.md)
N_GROUP, N_GATE, BOOT, DAY, BLOCK = 16384, 8192, 2000, 1440, 9 * 1440


class GenRec(Generator):
    """Generator whose background() also records the drawn start (recorder, global start minute). The body is gen.py's
    background() verbatim plus two record lines; smoke_station.py asserts identical output to Generator.background."""
    def background(self, B):
        i = torch.multinomial(self.start_p, B, replacement=True, generator=self.g)
        self.last_start, self.last_rec = self.starts[i], self.start_rec[i]          # added
        s = self.starts[i]
        idx = self.map[s[:, None] + torch.arange(15, device=self.dev)[None]]
        obs = idx >= 0
        dB = torch.where(obs[..., None], self.rows[idx.clamp(min=0)], torch.full((), float('nan'), device=self.dev))
        M = obs[..., None].expand(-1, -1, 25).clone()
        rec = self.start_rec[i]
        blank = (self.rec_is12k[rec] == 1) & (self.U(B) < self.cfg['p_12k_blank'])
        M[blank, :, 23:] = False
        if self.cfg['p_cell_drop'] > 0:
            on = self.U(B) < self.cfg['p_cell_drop']
            frac = self.U(B, lo=self.cfg['cell_drop_frac'][0], hi=self.cfg['cell_drop_frac'][1])
            M = M & ~(on[:, None, None] & (self.U(B, 15, 25) < frac[:, None, None]))
        if self.cfg['p_band_drop'] > 0:
            on = self.U(B) < self.cfg['p_band_drop']
            band = torch.randint(25, (B,), generator=self.g, device=self.dev)
            M = M & ~(on[:, None, None] & (torch.arange(25, device=self.dev)[None, None] == band[:, None, None]))
        if self.cfg['p_vstation'] > 0:
            on = (self.U(B) < self.cfg['p_vstation']).float()
            lvl = self.U(B, lo=-self.cfg['vs_lvl'], hi=self.cfg['vs_lvl'])
            tl = self.U(B, lo=-self.cfg['vs_tilt'], hi=self.cfg['vs_tilt']); cv = self.U(B, lo=-self.cfg['vs_curv'], hi=self.cfg['vs_curv'])
            col = lvl[:, None] + 0.5 * tl[:, None] * self.u[None] + cv[:, None] * (self.u[None] ** 2 - 1 / 3)
            dB = dB + on[:, None, None] * col[:, None, :]
        dB = torch.where(M, dB, torch.full((), float('nan'), device=self.dev))
        return dB, M, self.start_station[i]


def stations(prep):
    return [str(s) for s in np.load(prep)['stations']]


def gen_for(prep, recipe, dev, seed, only=None, exclude=None, cls=Generator):
    st = stations(prep)
    ex = [k for k, s in enumerate(st) if (only is not None and s not in only) or (exclude is not None and s in exclude)]
    return cls(prep, recipe, 'val', dev, seed=seed, overrides={'station_exclude': tuple(ex)} if ex else None)


def load_model(path, dev):
    ck = torch.load(path, map_location=dev, weights_only=False)
    m = build(ck['args']['model']).to(dev); m.load_state_dict(ck['model']); m.eval()
    return m, ck['args']


def score(m, dB, chunk=2048):
    ps, es = [], []
    with torch.no_grad():
        for i in range(0, dB.shape[0], chunk):
            s, e = predict(m, dB[i:i + chunk]); ps.append(s.float().cpu()); es.append(e.float().cpu())
    return torch.cat(ps).numpy(), torch.cat(es).numpy()


def cmd_gate(a):
    m, targs = load_model(a.model, a.device)
    ex = targs.get('station_exclude', []) or []
    G = gen_for(a.prep, 'B2', a.device, 106, exclude=ex)
    ps, ys = [], []
    for i in range(0, a.n, 4096):
        q = G.batch(min(4096, a.n - i)); p, _ = score(m, q['dB']); ps.append(p); ys.append(q['share'].cpu().numpy())
    r = float(np.sqrt(np.mean((np.concatenate(ps) - np.concatenate(ys)) ** 2)))
    thr = G3_SINGLE * (1 + GATE_TOL)
    o = dict(name=a.name, model=a.model, station_exclude=ex, gate_rmse=r, threshold=thr, passed=bool(r <= thr))
    vb = os.path.join(os.path.dirname(a.prep), 'val_B2.npz')
    if os.path.exists(vb) and not a.no_valb2:
        v = np.load(vb); n = min(8192, len(v['share'])); p, _ = score(m, torch.tensor(v['dB'][:n], device=a.device))
        o['val_B2_all_stations'] = float(np.sqrt(np.mean((p - v['share'][:n]) ** 2)))
    json.dump(o, open(a.out, 'w'), indent=1)
    print('gate %s: RMSE %.4f on its trained stations (threshold %.4f) -> %s; val_B2 (all stations) %s' % (
        a.name, r, thr, 'PASS' if o['passed'] else 'FAIL', o.get('val_B2_all_stations')), flush=True)


def build_windows(prep, dev, seed, only, n):
    G = gen_for(prep, 'B2', dev, seed, only=only, cls=GenRec)
    out = {k: [] for k in ('dB', 'share', 'present', 'wtype', 'station', 'rec', 'start')}
    for i in range(0, n, 4096):
        q = G.batch(min(4096, n - i))
        for k in ('dB', 'share', 'present', 'wtype', 'station'): out[k].append(q[k].cpu())
        out['rec'].append(G.last_rec.cpu()); out['start'].append(G.last_start.cpu())
    W = {k: torch.cat(v) for k, v in out.items()}
    st = stations(prep)
    assert set(W['station'].unique().tolist()) <= {st.index(s) for s in only}, 'window from a station outside the group'
    return W


def cmd_group(a):
    t0 = time.time(); g = GROUPS[a.group]; gi = list(GROUPS).index(a.group)
    models = dict(x.split('=', 1) for x in a.models)
    parts = [('main', g['eval'])] + ([('control', g['control'])] if g.get('control') else [])
    arrays, meta = {}, dict(group=a.group, models=models, parts={}, seed=a.seed + gi)
    for pi, (part, only) in enumerate(parts):
        W = build_windows(a.prep, a.device, a.seed + gi + 1000 * pi, only, a.n)
        n = len(W['share'])
        arrays[f'{part}_share'] = W['share'].numpy(); arrays[f'{part}_present'] = W['present'].numpy()
        arrays[f'{part}_wtype'] = W['wtype'].numpy(); arrays[f'{part}_station'] = W['station'].numpy()
        rec, start = W['rec'].numpy().astype(np.int64), W['start'].numpy().astype(np.int64)
        arrays[f'{part}_day'] = rec * 10 ** 8 + start // DAY; arrays[f'{part}_block'] = rec * 10 ** 8 + start // BLOCK
        dB = W['dB'].to(a.device)
        for name, path in models.items():
            m, targs = load_model(path, a.device)
            p, e = score(m, dB); arrays[f'{part}_pred_{name}'] = p; arrays[f'{part}_ev_{name}'] = e
            meta.setdefault('station_exclude', {})[name] = targs.get('station_exclude', [])
            del m
        meta['parts'][part] = dict(stations=only, n=n, n_days=int(len(np.unique(arrays[f'{part}_day']))))
    np.savez_compressed(a.out, meta=json.dumps(meta), **arrays)
    R = np.load(a.out, allow_pickle=False)
    names = list(models)
    msg = ', '.join('%s %.4f' % (k, np.sqrt(np.mean((R[f'main_pred_{k}'] - R['main_share']) ** 2))) for k in names)
    print('group %s (%d windows, %d day clusters): RMSE %s (%.1f min)' % (
        a.group, meta['parts']['main']['n'], meta['parts']['main']['n_days'], msg, (time.time() - t0) / 60), flush=True)


# ------------------------------------------------------------------ analysis
def ci95(x):
    x = np.asarray(x); x = x[np.isfinite(x)]
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))] if len(x) else [None, None]


def boot_W(keys, nboot, seed):
    u, inv = np.unique(keys, return_inverse=True)
    W = np.random.default_rng(seed).multinomial(len(u), np.full(len(u), 1 / len(u)), size=nboot).astype(float)
    return u, inv, W


def csum(inv, x, m, nu):
    return np.bincount(inv[m], weights=x[m], minlength=nu), np.bincount(inv[m], minlength=nu).astype(float)


def group_stats(Z, part, ref, loso, nboot, seed, cluster='day'):
    y = Z[f'{part}_share']; pr, ps = Z[f'{part}_pred_{ref}'], Z[f'{part}_pred_{loso}']
    er, es = Z[f'{part}_ev_{ref}'], Z[f'{part}_ev_{loso}']
    u, inv, W = boot_W(Z[f'{part}_{cluster}'], nboot, seed); nu = len(u); allm = np.ones(len(y), bool)
    sR, n = csum(inv, (pr - y) ** 2, allm, nu); sS, _ = csum(inv, (ps - y) ** 2, allm, nu)
    rR, rS = np.sqrt(sR.sum() / n.sum()), np.sqrt(sS.sum() / n.sum())
    with np.errstate(invalid='ignore', divide='ignore'):
        rep = np.sqrt((W @ sS) / (W @ n)) / np.sqrt((W @ sR) / (W @ n))
    o = dict(n_windows=int(len(y)), n_clusters=int(nu), rmse_R=float(rR), rmse_S=float(rS), ratio=float(rS / rR), ratio_ci95=ci95(rep))
    small = (Z[f'{part}_present'] > 0) & (y >= 0.0099) & (y < 0.05); empty = Z[f'{part}_present'] == 0
    for key, m, eR, eS in (('det_small_share', small, er, es), ('false_alarm', empty, er, es)):
        if m.any():
            a_, c_ = csum(inv, (eR > 0.5).astype(float), m, nu); b_, _ = csum(inv, (eS > 0.5).astype(float), m, nu)
            with np.errstate(invalid='ignore', divide='ignore'):
                d = (W @ b_) / (W @ c_) - (W @ a_) / (W @ c_)
            o[key] = dict(n=int(m.sum()), R=float(a_.sum() / c_.sum()), S=float(b_.sum() / c_.sum()),
                          S_minus_R=float((b_.sum() - a_.sum()) / c_.sum()), ci95=ci95(d))
    wt = Z[f'{part}_wtype']
    o['rmse_by_window_type'] = {lab: dict(n=int((wt == k).sum()), R=float(np.sqrt(np.mean((pr - y)[wt == k] ** 2))),
                                          S=float(np.sqrt(np.mean((ps - y)[wt == k] ** 2))))
                                for k, lab in enumerate(('empty', 'uncounted_only', 'vessel', 'vessel_and_uncounted')) if (wt == k).any()}
    o['bias'] = dict(R=float(np.mean(pr - y)), S=float(np.mean(ps - y)))
    return o, rep, (sR.sum() / n.sum(), sS.sum() / n.sum())


def cmd_pool(a):
    gates = {}
    for p in a.gates or []:
        g = json.load(open(p)); gates[g['name']] = g
    res = dict(gates=gates, groups={}, notes=[])
    ref_ok = gates.get('R', {}).get('passed', True)
    reps, mse = {}, {}
    for p in a.groups:
        Z = np.load(p, allow_pickle=False); meta = json.loads(str(Z['meta'])); g = meta['group']; loso = f'S_{g}'
        if 'R' not in meta['models'] or loso not in meta['models']:
            res['notes'].append(f'{g}: R or {loso} missing in {p}'); continue
        gi = list(GROUPS).index(g)
        o, rep, ms = group_stats(Z, 'main', 'R', loso, a.boot, a.seed + gi)
        o['ratio_9day_clusters'] = dict(zip(('ratio', 'ci95'), (o['ratio'], group_stats(Z, 'main', 'R', loso, a.boot, a.seed + gi, 'block')[0]['ratio_ci95'])))
        o['gate_passed'] = gates.get(loso, {}).get('passed', None); o['parts'] = meta['parts']
        if 'control_share' in Z.files:
            o['control_sea_point'] = group_stats(Z, 'control', 'R', loso, a.boot, a.seed + 100 + gi)[0]
        res['groups'][g] = o
        if o['gate_passed'] is not False:
            reps[g] = rep; mse[g] = ms
    if reps and ref_ok:
        names = sorted(reps)
        geo = np.exp(np.mean([np.log(reps[g]) for g in names], axis=0))
        pooled = float(np.exp(np.mean([np.log(res['groups'][g]['ratio']) for g in names])))
        pci = ci95(geo)
        if pci[0] is not None and pci[0] > 1.2: dec = 'station transfer cost confirmed'
        elif pci[0] is not None and pci[0] >= 0.9 and pci[1] <= 1.1: dec = 'no cost'
        else: dec = 'inconclusive'
        res['pooled'] = dict(groups=names, ratio_geometric_mean=pooled, ci95=pci, decision=dec,
                             ratio_of_summed_mse=float(np.sqrt(sum(m[1] for m in mse.values()) / sum(m[0] for m in mse.values()))))
    elif not ref_ok:
        res['pooled'] = dict(decision='no decision: reference model R failed the gate')
    # seed/data-noise check from the final all-models pass: RMSE(S_h)/RMSE(R) for h != g on group g
    for p in a.final or []:
        Z = np.load(p, allow_pickle=False); meta = json.loads(str(Z['meta'])); g = meta['group']
        y = Z['main_share']; rmse = {k: float(np.sqrt(np.mean((Z[f'main_pred_{k}'] - y) ** 2))) for k in meta['models']}
        if 'R' in rmse:
            others = {k: v / rmse['R'] for k, v in rmse.items() if k not in ('R', f'S_{g}')}
            res['groups'].setdefault(g, {})['final_pass'] = dict(rmse=rmse, ratio_loso=rmse.get(f'S_{g}', np.nan) / rmse['R'],
                                                                ratios_seen_models=others,
                                                                seen_range=[min(others.values()), max(others.values())] if others else None)
    json.dump(res, open(a.out, 'w'), indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    short = dict(pooled=res.get('pooled'), groups={g: dict(ratio=round(o.get('ratio', float('nan')), 3), ci95=o.get('ratio_ci95'),
                                                         rmse_R=o.get('rmse_R'), rmse_S=o.get('rmse_S'), days=o.get('n_clusters'),
                                                         gate=o.get('gate_passed'),
                                                         seen_range=o.get('final_pass', {}).get('seen_range'))
                                                  for g, o in res['groups'].items()},
                 gates={k: (round(v['gate_rmse'], 4), v['passed']) for k, v in gates.items()})
    print(json.dumps(short, indent=1, default=str))


def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest='cmd', required=True)
    for name in ('gate', 'group', 'pool'):
        s = sp.add_parser(name)
        s.add_argument('--prep', default=os.path.join(HERE, 'data', 'prep.npz')); s.add_argument('--out', required=True)
        s.add_argument('--seed', type=int, default=20261210)
        s.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    sp.choices['gate'].add_argument('--model', required=True); sp.choices['gate'].add_argument('--name', required=True)
    sp.choices['gate'].add_argument('--n', type=int, default=N_GATE)
    sp.choices['gate'].add_argument('--no_valb2', action='store_true')
    sp.choices['group'].add_argument('--group', required=True, choices=list(GROUPS))
    sp.choices['group'].add_argument('--models', nargs='+', required=True); sp.choices['group'].add_argument('--n', type=int, default=N_GROUP)
    sp.choices['pool'].add_argument('--groups', nargs='+', required=True); sp.choices['pool'].add_argument('--final', nargs='*')
    sp.choices['pool'].add_argument('--gates', nargs='*'); sp.choices['pool'].add_argument('--boot', type=int, default=BOOT)
    a = ap.parse_args()
    dict(gate=cmd_gate, group=cmd_group, pool=cmd_pool)[a.cmd](a)


if __name__ == '__main__':
    main()
