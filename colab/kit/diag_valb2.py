"""Diagnostic for a fold model's high val_B2 RMSE (9 Dec). Rebuilds val_B2's windows (make_val.py B2, validation split, seed 106,
all clips) while recording which passage clips each window holds, then reports RMSE separately for windows with only trained
clips, with an unheard vessel (arm c) clip and with an unheard clip of a heard vessel (arm b). Predictions in fp32 and under the
training autocast dtype (fp16 on T4), so precision can be ruled in or out. Also scores the stored val_B2.npz.

Usage: python diag_valb2.py --fold 0 --model /content/vessel_unseen/out/runs/F0/model.pt --out /content/vessel_unseen/out/diag_f0.json
"""
import sys, os, json, argparse, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from gen import Generator
from model import build, predict

ap = argparse.ArgumentParser()
ap.add_argument('--fold', type=int, required=True); ap.add_argument('--model', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--prep', default=os.path.join(HERE, 'data', 'prep.npz'))
ap.add_argument('--folds', default=os.path.join(HERE, 'data', 'folds.json'))
ap.add_argument('--n', type=int, default=8192)
ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
a = ap.parse_args(); dev = a.device
F = json.load(open(a.folds))['folds'][a.fold]
cset, bset = set(F['c_clip_idx']), set(F['b_clip_idx'])
ck = torch.load(a.model, map_location=dev, weights_only=False)
model = build(ck['args']['model']).to(dev); model.load_state_dict(ck['model']); model.eval()
half = torch.float16 if dev == 'cuda' and torch.cuda.get_device_capability()[0] < 8 else torch.bfloat16


def infer(dB, amp=False):
    out = []
    with torch.no_grad():
        for i in range(0, dB.shape[0], 2048):
            x = dB[i:i + 2048].to(dev)
            if amp and dev == 'cuda':
                with torch.autocast(device_type='cuda', dtype=half):
                    s, _ = predict(model, x)
            else:
                s, _ = predict(model, x)
            out.append(s.float().cpu())
    return torch.cat(out).numpy()


G = Generator(a.prep, 'B2', 'val', dev, seed=106)
rec, orig = [], G.render
G.render = lambda clip, active, ambient: (rec.append(torch.where(active > 0, clip, -1).cpu()) if not ambient else None,
                                          orig(clip, active, ambient))[1]
dBs, ys, C = [], [], []
for i in range(0, a.n, 4096):
    rec.clear(); q = G.batch(min(4096, a.n - i))
    dBs.append(q['dB'].cpu()); ys.append(q['share'].cpu().numpy()); C.append(torch.stack(rec, 1).numpy())
dB, y, C = torch.cat(dBs), np.concatenate(ys), np.concatenate(C)
has_c = np.isin(C, list(cset)).any(1); has_b = np.isin(C, list(bset)).any(1); trained_only = ~(has_c | has_b)
res = dict(fold=a.fold, model=a.model, n=int(len(y)), autocast_dtype=str(half),
           frac_windows=dict(trained_only=float(trained_only.mean()), unheard_vessel_c=float(has_c.mean()),
                             unheard_clip_b=float(has_b.mean())))
for name, amp in (('fp32', False), ('autocast', True)):
    p = infer(dB, amp)
    rm = lambda m: float(np.sqrt(np.mean((p[m] - y[m]) ** 2))) if m.any() else None
    res[name] = dict(all=rm(np.ones_like(trained_only)), trained_only=rm(trained_only), unheard_vessel_c=rm(has_c),
                     unheard_clip_b=rm(has_b & ~has_c), mean_pred_minus_true_c=float((p[has_c] - y[has_c]).mean()))
    if name == 'fp32': p32 = p
    else: res['max_abs_diff_fp32_vs_autocast'] = float(np.abs(p - p32).max())
vb = os.path.join(HERE, 'data', 'val_B2.npz')
if os.path.exists(vb):
    v = np.load(vb); n = min(8192, len(v['share']))
    res['val_B2_npz_first8192_fp32'] = float(np.sqrt(np.mean((infer(torch.tensor(v['dB'][:n])) - v['share'][:n]) ** 2)))
json.dump(res, open(a.out, 'w'), indent=1)
print(json.dumps(res, indent=1))
