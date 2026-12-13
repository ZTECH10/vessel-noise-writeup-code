"""Patched copy of vessel-fresh/work/train.py for the unseen-vessel experiment (original untouched; diff in README_COLAB.md).

Changes vs the original, nothing else:
 1. --holdout_vessels <folds.json> --fold k: lib indices in that fold's 'exclude_clip_idx' are removed from the generator's counted-passage pool
    (G.pass_idx / G.pass_len) right after the Generator is built, so they are never drawn. gen.py is NOT modified. Asserted.
 2. Mixed precision: bf16 autocast when the GPU supports it natively (compute capability >= 8: L4/A100, = the G3 path);
    fp16 autocast + GradScaler otherwise (T4). CPU/MPS: fp32 as before.
 3. Throughput line (stdout + log) ~60 s into the training loop, with an ETA; win/s now timed from the loop start.
 4. --ckpt <file>: full training state (model, optimiser, scheduler, scaler, step, fixed-set order, RNG) saved every
    --ckpt_min minutes (atomic replace) and resumed automatically if the file exists. The fixed set is rebuilt from the same
    seed on resume (deterministic generator); a checksum warns if it differs.
 5. Paths relative to this file (kit layout: kit/train.py, kit/data/*.npz); --prep to override.
 4b. --kaggle_store <dir> --kaggle_prefix fK: ckpt + log copied into the local mirror of the PRIVATE Kaggle dataset
    <KAGGLE_USERNAME>/vessel-unseen-test and uploaded as a new version at most every --kaggle_min minutes (background thread),
    model.pt at the end (kagglesync.py; credentials from env only). A missing local checkpoint is restored from the store,
    which the notebook fills from Kaggle on a new VM.
 7. Held-out runs also log RMSE on the fold's gate set (B2 validation windows from trained clips only, = eval_unseen.py's
    gate) at every EVAL, and assert the counted/uncounted pool composition (logged as 'pools').
 8. --vessel_frac 0.5 / 0.25 (with --fold): also drops whole training vessels (nested, class-stratified; holdout.dose_sets).
 9. --station_exclude <station names>: leave-station-out (gen.py's existing station_exclude); asserted and logged.
 6. --max_seconds: throughput test only (writes throughput.json in --out and exits without saving a model).
G3 = --recipe B2ma --model old2 --oldtrain 1 --steps 18750 --batch 512 --lr 0.002 --fixed 1200000 --eval_every 6250
     --val data/val_A2.npz data/val_B2.npz  (vessel-fresh/work/modal_launch.sh; RESULTS.md 7 Dec).
"""
import sys, os, time, json, argparse, math, shutil, numpy as np, torch, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from gen import Generator
from model import build, feats_for, share_of, predict
from holdout import exclude_ids, exclude_ids_dose, apply_holdout

ap = argparse.ArgumentParser()
ap.add_argument('--recipe', default='A'); ap.add_argument('--seed', type=int, default=1)
ap.add_argument('--model', default='transformer'); ap.add_argument('--steps', type=int, default=20000)
ap.add_argument('--batch', type=int, default=1024); ap.add_argument('--lr', type=float, default=3e-4)
ap.add_argument('--out', required=True); ap.add_argument('--val', nargs='*', default=[])
ap.add_argument('--eval_every', type=int, default=2000); ap.add_argument('--w_cell', type=float, default=0.5)
ap.add_argument('--w_bce', type=float, default=0.01); ap.add_argument('--compile', type=int, default=0)
ap.add_argument('--fixed', type=int, default=0); ap.add_argument('--oldtrain', type=int, default=0)
ap.add_argument('--prep', default=os.path.join(HERE, 'data', 'prep.npz'))
ap.add_argument('--holdout_vessels', default='')                # PATCH 1: folds.json from make_folds.py
ap.add_argument('--fold', type=int, default=-1)                  #          which fold's exclude_clip_idx to drop
ap.add_argument('--station_exclude', nargs='*', default=[])     # PATCH 9: leave-station-out, station names (e.g. 02_Durban) never drawn as backgrounds
ap.add_argument('--vessel_frac', type=float, default=1.0)       # PATCH 8: dose-response, keep 1.0 / 0.5 / 0.25 of the fold's training vessels
ap.add_argument('--max_seconds', type=float, default=0)          # throughput test: stop the loop after this many seconds
ap.add_argument('--ckpt', default='')                           # PATCH 4
ap.add_argument('--ckpt_min', type=float, default=10.0)
ap.add_argument('--kaggle_store', default='')                   # PATCH 4b: local mirror folder of the private Kaggle dataset
ap.add_argument('--kaggle_prefix', default='f0')                 #           file prefix in it, e.g. f0 -> f0_ckpt.pt
ap.add_argument('--kaggle_min', type=float, default=15.0)        #           at most one dataset version per this many minutes
ap.add_argument('--amp', default='auto', choices=['auto', 'bf16', 'fp16', 'off'])   # PATCH 2
ap.add_argument('--gate_val', type=int, default=1)               # PATCH 7: log RMSE on the trained-clip gate set
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
dev = os.environ.get('DEV') or ('cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu'))
torch.manual_seed(a.seed); np.random.seed(a.seed)
_stations = [str(s) for s in np.load(a.prep)['stations']]
assert all(s in _stations for s in a.station_exclude), f'unknown station in {a.station_exclude}; known: {_stations}'
_sx = tuple(_stations.index(s) for s in a.station_exclude)
G = Generator(a.prep, a.recipe, 'train', dev, seed=1000 * a.seed + 7, overrides={'station_exclude': _sx} if _sx else None)
if _sx:                                             # guard: no training start may come from an excluded station
    assert float(G.start_p[torch.isin(G.start_station, torch.tensor(_sx, device=G.start_station.device))].sum()) == 0.0
excluded = []
if a.holdout_vessels:                                           # PATCH 1: drop held-out clips from the counted pool
    excluded = exclude_ids(a.holdout_vessels, a.fold) if a.vessel_frac >= 1.0 else \
        exclude_ids_dose(a.holdout_vessels, a.prep, a.fold, a.vessel_frac)
    apply_holdout(G, excluded)
# pool guard: counted / uncounted pools must be exactly the recipe's kinds (minus held-out clips); logged below
_kind = np.load(a.prep)['lib_kind']
_pk, _ak = _kind[G.pass_idx.cpu().numpy()], _kind[G.amb_idx.cpu().numpy()]
assert set(_pk.tolist()) <= set(G.cfg['pass_kinds']) and set(_ak.tolist()) <= set(G.cfg['amb_kinds'])
assert len(_pk) == int(np.isin(_kind, G.cfg['pass_kinds']).sum()) - len(excluded), 'counted pool size wrong'
assert len(_ak) == int(np.isin(_kind, G.cfg['amb_kinds']).sum()) - (len(G.cfg['amb_hold']) if G.cfg['amb_hold_mode'] == 'exclude' else 0), \
    'uncounted pool changed'
pools = dict(counted=len(_pk), counted_kinds=np.bincount(_pk, minlength=3).tolist(), uncounted=len(_ak),
             uncounted_kinds=np.bincount(_ak, minlength=3).tolist())
model = build(a.model).to(dev)
features = feats_for(model)
fwd = torch.compile(model) if a.compile else model
nparam = sum(p.numel() for p in model.parameters())
if a.oldtrain:      # AdamW lr a.lr, wd 1e-4, OneCycle with 5% warm-up (user fact from the .9597 file's code)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.05)
else:
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    warm = 500
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1, s / a.steps)))))
vals = {os.path.basename(v)[:-4]: {k: torch.tensor(x) for k, x in np.load(v).items()} for v in a.val}
if excluded and a.gate_val:                         # PATCH 7: the fold's pre-registered gate set, logged at every EVAL
    _Gg = Generator(a.prep, 'B2', 'val', dev, seed=106); apply_holdout(_Gg, excluded)   # = eval_unseen.py's gate windows
    _q = [_Gg.batch(4096) for _ in range(2)]
    vals['gate_B2_trained_clips'] = {k: torch.cat([x[k] for x in _q]).cpu() for k in ('dB', 'share')}
    del _Gg, _q
# PATCH 2: bf16 on GPUs with native bf16 (cc >= 8), else fp16 + GradScaler
amp_dtype = None
if dev == 'cuda' and a.amp != 'off':
    native_bf16 = torch.cuda.get_device_capability()[0] >= 8
    amp_dtype = {'bf16': torch.bfloat16, 'fp16': torch.float16}.get(a.amp, torch.bfloat16 if native_bf16 else torch.float16)
amp = dict(device_type='cuda', dtype=amp_dtype) if amp_dtype is not None else None
scaler = torch.amp.GradScaler('cuda', enabled=(amp_dtype == torch.float16))
log = open(os.path.join(a.out, 'log.txt'), 'a')


def say(msg):
    print(msg, file=log, flush=True); print(msg, flush=True)


def evaluate(n=8192):
    model.eval(); res = {}
    with torch.no_grad():
        for name, v in vals.items():
            ps = []
            for i in range(0, min(n, len(v['share'])), 2048):
                dB = v['dB'][i:i + 2048].to(dev)
                with torch.autocast(**amp) if amp else torch.no_grad():
                    s, _ = predict(model, dB)
                ps.append(s.float().cpu())
            p = torch.cat(ps); y = v['share'][:len(p)]
            res[name] = float(torch.sqrt(((p - y) ** 2).mean()))
    model.train(); return res


t0 = time.time()
gpu = torch.cuda.get_device_name() if dev == 'cuda' else dev
say(json.dumps(dict(vars(a), dev=dev, gpu=gpu, amp=str(amp_dtype), nparam=nparam, n_pass_pool=int(len(G.pass_idx)),
                    n_excluded=len(excluded), pools=pools,
                    station_weights={s: round(float(w), 4) for s, w in zip(_stations, G.station_w)})))
if excluded:
    say('NOTE: val_B2 contains this fold\'s held-out clips (~18% of its windows), so its RMSE includes the unheard-clip error being '
        'measured; the pre-registered gate is gate_B2_trained_clips (<= 0.0220 full size, <= 0.0238 reduced)')
if a.fixed:                                         # fixed training set, reshuffled each epoch
    keys = ('dB', 'share', 'fcell', 'present')
    FX = None
    for i0 in range(0, a.fixed, 8192):            # fill preallocated tensors chunk by chunk (no concat copy)
        q = G.batch(8192); n = min(8192, a.fixed - i0)
        if FX is None:
            FX = {k: torch.empty((a.fixed,) + tuple(q[k].shape[1:]), device=dev,
                                 dtype=torch.float16 if k == 'fcell' else q[k].dtype) for k in keys}
        for k in keys: FX[k][i0:i0 + n] = q[k][:n]
    perm = torch.randperm(a.fixed, device=dev); pos = 0
    fx_sum = float(FX['share'].double().sum())
    say('fixed set %d windows built in %.1f min (share checksum %.6f)' % (a.fixed, (time.time() - t0) / 60, fx_sum))

start = 1
def kg_sync(final=False):                              # PATCH 4b: push ckpt/log (model at the end) to the private Kaggle dataset
    if not a.kaggle_store: return
    try:
        if a.ckpt and os.path.exists(a.ckpt): kagglesync.put(a.kaggle_store, a.ckpt, a.kaggle_prefix + '_ckpt.pt')
        kagglesync.put(a.kaggle_store, os.path.join(a.out, 'log.txt'), a.kaggle_prefix + '_log.txt')
        if final:
            kagglesync.put(a.kaggle_store, os.path.join(a.out, 'model.pt'), a.kaggle_prefix + '_model.pt')
            kagglesync.drop(a.kaggle_store, a.kaggle_prefix + '_ckpt.pt')      # finished: keep the model, not the optimiser state
        kagglesync.sync(a.kaggle_store, '%s step %d%s' % (a.kaggle_prefix, step_now, ' done' if final else ''),
                        min_interval_s=a.kaggle_min * 60, wait=final)
    except SystemExit:
        raise
    except Exception as e:
        print('Kaggle sync skipped (continuing; local copy kept):', type(e).__name__, flush=True)


step_now = 0
if a.kaggle_store:
    import kagglesync
    kp = os.path.join(a.kaggle_store, a.kaggle_prefix + '_ckpt.pt')
    if a.ckpt and not os.path.exists(a.ckpt) and os.path.exists(kp):     # store was filled by kagglesync.init (notebook)
        shutil.copy2(kp, a.ckpt); print('checkpoint restored from the Kaggle copy', flush=True)
        kl = os.path.join(a.kaggle_store, a.kaggle_prefix + '_log.txt'); lp = os.path.join(a.out, 'log.txt')
        if os.path.exists(kl):                                            # keep the earlier sessions' log lines
            log.close(); cur = open(lp).read(); open(lp, 'w').write(open(kl).read() + cur); log = open(lp, 'a')
if a.ckpt and os.path.exists(a.ckpt):               # PATCH 4: resume
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
    model.load_state_dict(ck['model']); opt.load_state_dict(ck['opt']); sched.load_state_dict(ck['sched'])
    scaler.load_state_dict(ck['scaler']); start = ck['step'] + 1
    torch.set_rng_state(ck['rng_cpu'])
    if dev == 'cuda' and ck.get('rng_cuda') is not None: torch.cuda.set_rng_state(ck['rng_cuda'])
    if a.fixed:
        perm = ck['perm'].to(dev); pos = ck['pos']
        if abs(ck['fx_sum'] - fx_sum) > 1e-6 * max(1.0, abs(fx_sum)):
            say('WARNING: rebuilt fixed set differs from the checkpointed one (%.6f vs %.6f); continuing' % (fx_sum, ck['fx_sum']))
    say('RESUMED from %s at step %d' % (a.ckpt, ck['step']))


def save_ckpt(step):
    global step_now
    step_now = step
    if not a.ckpt: return
    ck = dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), scaler=scaler.state_dict(), step=step,
              rng_cpu=torch.get_rng_state(), rng_cuda=torch.cuda.get_rng_state() if dev == 'cuda' else None, args=vars(a))
    if a.fixed: ck.update(perm=perm.cpu(), pos=pos, fx_sum=fx_sum)
    tmp = a.ckpt + '.tmp'
    torch.save(ck, tmp); os.replace(tmp, a.ckpt)
    say('checkpoint step %d -> %s' % (step, a.ckpt))
    kg_sync()


tl = time.time(); t_ck = tl; said_tp = False; nonfinite = 0
for step in range(start, a.steps + 1):
    if a.fixed:
        if pos + a.batch > a.fixed:
            perm = torch.randperm(a.fixed, device=dev); pos = 0
        ix = perm[pos:pos + a.batch]; pos += a.batch
        b = {k: FX[k][ix].float() for k in keys}
    else:
        b = G.batch(a.batch)
    X, E, M = features(b['dB'])
    if amp:
        with torch.autocast(**amp):
            f, p = fwd(X)
    else:
        f, p = fwd(X)
    f = f.float(); p = p.float()
    s = share_of(f, E)
    l_share = F.mse_loss(s, b['share'])
    l_bce = F.binary_cross_entropy_with_logits(p, b['present'])
    if a.oldtrain:  # MSE(share) + 1.0 x energy-weighted per-cell BCE + 0.05 x presence BCE
        bce_c = F.binary_cross_entropy(f.clamp(1e-6, 1 - 1e-6), b['fcell'].clamp(0, 1), reduction='none')
        l_cell = ((E * bce_c).sum((1, 2)) / E.sum((1, 2))).mean()
        loss = l_share + 1.0 * l_cell + 0.05 * l_bce
    else:
        l_cell = ((E * (f - b['fcell']) ** 2).sum((1, 2)) / E.sum((1, 2))).mean()
        loss = l_share + a.w_cell * l_cell + a.w_bce * l_bce
    if not torch.isfinite(loss): nonfinite += 1
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()                  # identity when the scaler is disabled (bf16 / fp32)
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(opt); scaler.update(); sched.step()
    el = time.time() - tl; done = step - start + 1
    if step % 200 == 0 or step == start:
        print('step %d  rmse_batch %.4f  cell %.4f  bce %.3f  lr %.2e  %.0f win/s  nonfinite %d' % (
            step, math.sqrt(l_share.item()), l_cell.item(), l_bce.item(), sched.get_last_lr()[0], done * a.batch / max(el, 1e-9),
            nonfinite), file=log, flush=True)
    if not said_tp and el >= 60:                    # PATCH 3: throughput in the first minute
        said_tp = True; wps = done * a.batch / el
        say('THROUGHPUT %.0f win/s (%d steps in %.0f s); this model needs %.1f more min of training'
            % (wps, done, el, (a.steps - step) * a.batch / wps / 60))
    if vals and (step % a.eval_every == 0 or step == a.steps):
        say('EVAL step %d %s' % (step, json.dumps(evaluate())))
    if a.ckpt and time.time() - t_ck >= a.ckpt_min * 60 and step < a.steps:
        save_ckpt(step); t_ck = time.time()
    if a.max_seconds and el >= a.max_seconds:
        wps = done * a.batch / el
        json.dump(dict(win_per_s=wps, steps=done, seconds=el, gpu=gpu, amp=str(amp_dtype), batch=a.batch),
                  open(os.path.join(a.out, 'throughput.json'), 'w'))
        say('THROUGHPUT TEST %.0f win/s; stopping (no model saved)' % wps); sys.exit(0)
torch.save(dict(model=model.state_dict(), args=vars(a), nparam=nparam), os.path.join(a.out, 'model.pt'))
if a.ckpt: save_ckpt(a.steps)
say('DONE %.1f min (this session; nonfinite losses %d)' % ((time.time() - t0) / 60, nonfinite))
kg_sync(final=True)
