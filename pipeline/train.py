"""Train one model on fresh generated windows (DESIGN.md §7).
Usage: python pipeline/train.py --recipe A --seed 1 --model transformer --steps 20000 --out work/runs/A_s1 --val work/data/val_A.npz work/data/val_B.npz
"""
import sys, os, time, json, argparse, math, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen import Generator
from model import build, feats_for, share_of, predict

ap = argparse.ArgumentParser()
ap.add_argument('--recipe', default='A'); ap.add_argument('--seed', type=int, default=1)
ap.add_argument('--model', default='transformer'); ap.add_argument('--steps', type=int, default=20000)
ap.add_argument('--batch', type=int, default=1024); ap.add_argument('--lr', type=float, default=3e-4)
ap.add_argument('--out', required=True); ap.add_argument('--val', nargs='*', default=[])
ap.add_argument('--eval_every', type=int, default=2000); ap.add_argument('--w_cell', type=float, default=0.5)
ap.add_argument('--w_bce', type=float, default=0.01); ap.add_argument('--compile', type=int, default=0)
ap.add_argument('--fixed', type=int, default=0); ap.add_argument('--oldtrain', type=int, default=0)   # 1: .9597 file's optimiser + loss   # >0: train on this many pre-generated windows (epochs = steps*batch/fixed)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
dev = os.environ.get('DEV') or ('cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu'))
torch.manual_seed(a.seed); np.random.seed(a.seed)
G = Generator(os.path.join(os.environ.get('WORK', 'work'), 'data', 'prep.npz'), a.recipe, 'train', dev, seed=1000 * a.seed + 7)
model = build(a.model).to(dev)
features = feats_for(model)
fwd = torch.compile(model) if a.compile else model     # compiled callable for training steps only
nparam = sum(p.numel() for p in model.parameters())
if a.oldtrain:      # AdamW lr a.lr, wd 1e-4, OneCycle with 5% warm-up (user fact from the .9597 file's code)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.05)
else:
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    warm = 500
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1, s / a.steps)))))
vals = {os.path.basename(v)[:-4]: {k: torch.tensor(x) for k, x in np.load(v).items()} for v in a.val}
amp = dict(device_type='cuda', dtype=torch.bfloat16) if dev == 'cuda' else None
log = open(os.path.join(a.out, 'log.txt'), 'a')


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
print(json.dumps(dict(vars(a), dev=dev, nparam=nparam)), file=log, flush=True)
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
    print('fixed set %d windows built in %.1f min' % (a.fixed, (time.time() - t0) / 60), file=log, flush=True)
for step in range(1, a.steps + 1):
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
    opt.zero_grad(set_to_none=True); loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step(); sched.step()
    if step % 200 == 0 or step == 1:
        msg = 'step %d  rmse_batch %.4f  cell %.4f  bce %.3f  lr %.2e  %.0f win/s' % (
            step, math.sqrt(l_share.item()), l_cell.item(), l_bce.item(), sched.get_last_lr()[0], step * a.batch / (time.time() - t0))
        print(msg, file=log, flush=True)
    if vals and (step % a.eval_every == 0 or step == a.steps):
        print('EVAL step %d %s' % (step, json.dumps(evaluate())), file=log, flush=True)
torch.save(dict(model=model.state_dict(), args=vars(a), nparam=nparam), os.path.join(a.out, 'model.pt'))
print('DONE %.1f min' % ((time.time() - t0) / 60), file=log, flush=True)
