"""Held-out evaluation on synthetic mixtures built ONLY from held-out South African time.

Held-out set (made by the training pipeline, never trained on): whole 9-day blocks of every recorder (~15% of time) at the
stations with enough data, plus one station held out entirely (10 Sea Point). Each window = real background minutes + a
public vessel clip (or none) added in linear energy; the label is the added energy share, so we can score.

Compares the trained ensemble with three simple baselines and runs ablations:
  baselines : zero (predict 0), mean (predict the training-world mean share), floor (received energy above each band's
              own quietest level in the window, a classic 'energy above background' estimator)
  ablations : low bands removed (< 200 Hz), high bands removed (> 2 kHz), minutes shuffled, one model instead of 8
  occlusion : each band hidden in turn, mean absolute change of the prediction (which bands drive the estimate)

Usage: python scripts/02_heldout_eval.py --val <val.npz> --runs <run dirs> --out results/heldout.json [--occl_n 4000]
       [--preds_out results/heldout_preds.npz [--only_preds]]
"""
import argparse, json, os, sys, time
import numpy as np, torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from wu.model import build, predict

torch.set_num_threads(int(os.environ.get('NT', 4)))
STATIONS = ['01 Richards Bay', '02 Durban', '03 Cape Recife', '04 Bird Island', '05 St Croix Island', '06 Riy Banks',
            '07 St Francis', '09 Fish Hoek', '10 Sea Point (never seen)', '13 Saldanha Bay']
ap = argparse.ArgumentParser()
ap.add_argument('--val', required=True); ap.add_argument('--runs', nargs='+', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--occl_n', type=int, default=4000); ap.add_argument('--train_mean', type=float, default=None)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--preds_out', default=None, help='save per-window predictions (npz) for block bootstraps')
ap.add_argument('--only_preds', action='store_true', help='stop after saving per-window predictions')
ap.add_argument('--device', default='mps' if torch.backends.mps.is_available() else 'cpu')
a = ap.parse_args()
rng = np.random.default_rng(a.seed)

d = np.load(a.val, allow_pickle=True)
X, y, st, present = d['dB'].astype(np.float32), d['share'].astype(np.float64), d['station'], d['present']
models = []
for r in a.runs:
    ck = torch.load(os.path.join(r, 'model.pt'), map_location='cpu', weights_only=False)
    m = build(ck['args']['model']); m.load_state_dict(ck['model']); m.eval().to(a.device); models.append(m)


def run(Xa, ms=None, bs=4096):
    ms = ms or models
    S, P = [], []
    for i in range(0, len(Xa), bs):
        t = torch.from_numpy(Xa[i:i + bs]).to(a.device)
        with torch.no_grad():
            o = [predict(m, t) for m in ms]
        S.append(torch.stack([q[0] for q in o]).float().cpu().numpy()); P.append(torch.stack([q[1] for q in o]).float().cpu().numpy())
    return np.concatenate(S, 1), np.concatenate(P, 1)          # (models, n)


def rmse(p, t): return float(np.sqrt(np.mean((np.clip(p, 0, 1) - t) ** 2)))


def auc(score, lab):
    lab = lab.astype(bool); pos, neg = score[lab], score[~lab]
    if len(pos) == 0 or len(neg) == 0: return float('nan')
    r = np.argsort(np.argsort(np.concatenate([pos, neg]))) + 1
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def boot_ci(p, t, n=1000):
    idx = rng.integers(0, len(t), (n, len(t)))
    v = np.sqrt(((np.clip(p, 0, 1)[idx] - t[idx]) ** 2).mean(1))
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def floor_baseline(Xa):
    E = 10 ** (Xa / 10)
    obs = np.isfinite(E)
    q = np.nanpercentile(np.where(obs, E, np.nan), 10, axis=1, keepdims=True)    # per-band quiet level in the window
    ex = np.where(obs, np.clip(E - q, 0, None), 0).sum((1, 2))
    tot = np.where(obs, E, 0).sum((1, 2))
    return ex / np.maximum(tot, 1e-30)


t0 = time.time(); out = {'n': int(len(y)), 'val': os.path.basename(a.val), 'models': len(models)}
S, P = run(X); ens = S.mean(0); evid = P.mean(0)
if a.preds_out:
    np.savez(a.preds_out, share=S.astype(np.float32), evidence=P.astype(np.float32), y=y.astype(np.float32), present=present, station=st)
    print('saved', a.preds_out, S.shape, f'{time.time()-t0:.0f}s', flush=True)
    if a.only_preds: sys.exit(0)
tm = a.train_mean if a.train_mean is not None else float(y.mean())
preds = {'ensemble (8 models)': ens, 'one model': S[0], 'baseline: zero': np.zeros_like(y), f'baseline: constant {tm:.3f}': np.full_like(y, tm),
         'baseline: energy above floor': floor_baseline(X)}
out['overall'] = {k: dict(rmse=rmse(v, y), ci95=boot_ci(v, y)) for k, v in preds.items()}
out['auc_evidence'] = auc(evid, present > 0)
out['seed_spread_mean_sd'] = float(S.std(0).mean())
bins = [(-1, 0), (0, .05), (.05, .2), (.2, .5), (.5, 1.01)]
out['by_share_bin'] = {f'{lo if lo >= 0 else 0}-{hi if hi <= 1 else 1}': dict(n=int(((y > lo) & (y <= hi)).sum()),
                       ens=rmse(ens[(y > lo) & (y <= hi)], y[(y > lo) & (y <= hi)]), floor=rmse(preds['baseline: energy above floor'][(y > lo) & (y <= hi)], y[(y > lo) & (y <= hi)]))
                       for lo, hi in bins if ((y > lo) & (y <= hi)).any()}
out['by_station'] = {}
for s in np.unique(st):
    k = st == s
    out['by_station'][STATIONS[int(s)]] = dict(n=int(k.sum()), ens=rmse(ens[k], y[k]), ci95=boot_ci(ens[k], y[k], 400),
                                               floor=rmse(preds['baseline: energy above floor'][k], y[k]), zero=rmse(np.zeros(k.sum()), y[k]))
print(f'base done {time.time()-t0:.0f}s', flush=True)

# ablations (ensemble)
abl = {}
Xl = X.copy(); Xl[:, :, :9] = np.nan; abl['low bands removed (<200 Hz)'] = rmse(run(Xl)[0].mean(0), y)
Xh = X.copy(); Xh[:, :, 18:] = np.nan; abl['high bands removed (>2 kHz)'] = rmse(run(Xh)[0].mean(0), y)
perm = np.stack([rng.permutation(15) for _ in range(len(X))]); Xs = np.take_along_axis(X, perm[:, :, None], 1)
abl['minutes shuffled'] = rmse(run(Xs)[0].mean(0), y)
out['ablations'] = abl
print(f'ablations done {time.time()-t0:.0f}s', flush=True)

# band occlusion on a subsample, two models (interpretability)
sub = rng.choice(len(X), min(a.occl_n, len(X)), replace=False); Xo = X[sub]
base2 = run(Xo, models[:2])[0].mean(0)
occ = []
for b in range(25):
    Xb = Xo.copy(); Xb[:, :, b] = np.nan
    occ.append(float(np.abs(run(Xb, models[:2])[0].mean(0) - base2).mean()))
out['band_occlusion_mean_abs_change'] = occ
out['seconds'] = round(time.time() - t0)
os.makedirs(os.path.dirname(a.out), exist_ok=True); json.dump(out, open(a.out, 'w'), indent=1)
print(json.dumps({k: out[k] for k in ['overall', 'auc_evidence', 'ablations']}, indent=1))
