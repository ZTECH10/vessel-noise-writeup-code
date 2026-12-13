"""Two numbers on mixtures built from TRAINING blocks (pipeline generator, split 'train', recipe B2 — the held-out set's recipe —
seed 7; the code asserts that no background comes from a held-out block):
1. the 'seen backgrounds' rung of the transfer ladder: the 8-model ensemble's error on new mixtures over backgrounds it trained on;
2. a learned baseline: ridge regression on 100 band statistics (per band: median, max, max − median of the minute levels, and the
   band's share of window energy), regularisation chosen by 5-fold cross-validation on the training-block mixtures, scored once on
   the held-out set with the block bootstrap of scripts/02c_heldout_blocks.py.
Usage: python scripts/26_train_world.py --runs <8 run dirs> [--prep work/data/prep.npz --val work/data/val_B2.npz]
Output: results/train_world.json
"""
import argparse, json, os, sys
import numpy as np, pandas as pd, torch

ROOT = os.path.join(os.path.dirname(__file__), '..'); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, 'pipeline'))
from wu.realwin import load_models, run_models

torch.set_num_threads(int(os.environ.get('NT', 2)))
ap = argparse.ArgumentParser()
ap.add_argument('--runs', nargs='+', required=True); ap.add_argument('--prep', default='work/data/prep.npz'); ap.add_argument('--val', default='work/data/val_B2.npz')
ap.add_argument('--n', type=int, default=20000); ap.add_argument('--device', default='mps' if torch.backends.mps.is_available() else 'cpu')
a = ap.parse_args()
rng = np.random.default_rng(0)
from gen import Generator
z = np.load(a.prep, allow_pickle=True)
G = Generator(a.prep, 'B2', 'train', 'cpu', seed=7)
pool = G.starts.cpu().numpy()
assert np.isin(pool, z['starts_train_5']).all() and not np.isin(pool, z['starts_val_5']).any()
parts = [G.batch(4096) for _ in range((a.n + 4095) // 4096)]
Xt = torch.cat([p['dB'] for p in parts])[:a.n].numpy(); yt = torch.cat([p['share'] for p in parts])[:a.n].numpy().astype(np.float64)
del G, parts, z
rmse = lambda p, t: float(np.sqrt(np.mean((np.clip(p, 0, 1) - t) ** 2)))
models = load_models(a.runs, a.device)
S, _ = run_models(models, Xt, a.device); seen = rmse(S.mean(0), yt)


def feats(X):
    X = X.astype(np.float64)
    with np.errstate(all='ignore'):
        med, mx = np.nanmedian(X, 1), np.nanmax(X, 1)
    E = np.where(np.isfinite(X), 10 ** (X / 10), 0).sum(1); eb = E / np.maximum(E.sum(1, keepdims=True), 1e-30)
    F = np.concatenate([med, mx, mx - med, eb], 1)
    return np.nan_to_num(F, nan=0.0)


Ft = feats(Xt); mu, sd = Ft.mean(0), Ft.std(0) + 1e-9; Ft = (Ft - mu) / sd
def fit(F, y, lam):
    A = np.c_[np.ones(len(F)), F]; R = lam * np.eye(A.shape[1]); R[0, 0] = 0
    return np.linalg.solve(A.T @ A + R, A.T @ y)
pred = lambda w, F: np.c_[np.ones(len(F)), F] @ w
folds = rng.integers(0, 5, len(yt)); cv = {}
for lam in (0.01, 0.1, 1, 10, 100, 1000, 10000):
    cv[lam] = float(np.sqrt(np.mean(np.concatenate([(np.clip(pred(fit(Ft[folds != k], yt[folds != k], lam), Ft[folds == k]), 0, 1) - yt[folds == k]) ** 2 for k in range(5)]))))
lam = min(cv, key=cv.get); w = fit(Ft, yt, lam)
v = np.load(a.val); yv = v['share'].astype(np.float64); pv = np.clip(pred(w, (feats(v['dB']) - mu) / sd), 0, 1)
W = pd.read_csv('results/heldout_windows.csv').sort_values('window')
grp = np.where(W.minutes_matched > 0, W.station + '|' + W.recorder + '|' + W.block.astype(str), W.station + '|unplaced')
codes, g = np.unique(grp, return_inverse=True); se = np.bincount(g, (pv - yv) ** 2, len(codes)); cnt = np.bincount(g, minlength=len(codes))
dr = rng.integers(0, len(codes), (1000, len(codes))); bs = np.sqrt(se[dr].sum(1) / cnt[dr].sum(1))
out = dict(n_train_world=int(len(yt)), seen_backgrounds_ensemble_rmse=seen, ridge=dict(features=100, lambda_cv=lam, cv_rmse=cv,
           heldout_rmse=rmse(pv, yv), heldout_ci_block=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
           heldout_rmse_no_ship=rmse(pv[yv == 0], yv[yv == 0])))
json.dump(out, open('results/train_world.json', 'w'), indent=1, default=float); print(json.dumps(out, indent=1, default=float))
