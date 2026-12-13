"""A non-linear learned baseline for Table 1: histogram gradient boosting (scikit-learn HistGradientBoostingRegressor) on the
same 100 band statistics and the same 20,000 training-block mixtures as the ridge baseline of scripts/26_train_world.py
(pipeline generator, split 'train', recipe B2, seed 7; the code asserts that no background comes from a held-out block).
Settings are fixed in advance (no tuning on the held-out set): squared error, learning rate 0.1, up to 500 trees with early
stopping on 10% of the training mixtures, max 31 leaves, min 20 samples per leaf, seed 0. Scored once on the held-out set with
the block bootstrap of scripts/02c_heldout_blocks.py.
Light: CPU, NT threads (default 2), < 1.5 GB.
Usage: NT=2 python scripts/36_hgb_baseline.py [--prep work/data/prep.npz --val work/data/val_B2.npz]
Output: results/hgb_baseline.json
"""
import argparse, json, os, resource, sys, time
os.environ.setdefault('OMP_NUM_THREADS', os.environ.get('NT', '2'))
import numpy as np, pandas as pd, torch
from sklearn.ensemble import HistGradientBoostingRegressor
import sklearn

ROOT = os.path.join(os.path.dirname(__file__), '..'); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, 'pipeline'))
torch.set_num_threads(int(os.environ.get('NT', 2)))
ap = argparse.ArgumentParser(); ap.add_argument('--prep', default='work/data/prep.npz'); ap.add_argument('--val', default='work/data/val_B2.npz')
ap.add_argument('--n', type=int, default=20000)
a = ap.parse_args()
t0 = time.time(); rng = np.random.default_rng(0)
from gen import Generator
z = np.load(a.prep, allow_pickle=True)
G = Generator(a.prep, 'B2', 'train', 'cpu', seed=7)                         # the ridge baseline's training mixtures
pool = G.starts.cpu().numpy()
assert np.isin(pool, z['starts_train_5']).all() and not np.isin(pool, z['starts_val_5']).any()
parts = [G.batch(4096) for _ in range((a.n + 4095) // 4096)]
Xt = torch.cat([p['dB'] for p in parts])[:a.n].numpy(); yt = torch.cat([p['share'] for p in parts])[:a.n].numpy().astype(np.float64)
del G, parts, z
rmse = lambda p, t: float(np.sqrt(np.mean((np.clip(p, 0, 1) - t) ** 2)))


def feats(X):                                                                 # identical to scripts/26_train_world.py
    X = X.astype(np.float64)
    with np.errstate(all='ignore'):
        med, mx = np.nanmedian(X, 1), np.nanmax(X, 1)
    E = np.where(np.isfinite(X), 10 ** (X / 10), 0).sum(1); eb = E / np.maximum(E.sum(1, keepdims=True), 1e-30)
    return np.nan_to_num(np.concatenate([med, mx, mx - med, eb], 1), nan=0.0)


Ft = feats(Xt); del Xt
m = HistGradientBoostingRegressor(loss='squared_error', learning_rate=0.1, max_iter=500, max_leaf_nodes=31, min_samples_leaf=20,
                                  early_stopping=True, validation_fraction=0.1, random_state=0).fit(Ft, yt)
v = np.load(a.val); yv = v['share'].astype(np.float64); pv = np.clip(m.predict(feats(v['dB'])), 0, 1)
W = pd.read_csv('results/heldout_windows.csv').sort_values('window')
grp = np.where(W.minutes_matched > 0, W.station + '|' + W.recorder + '|' + W.block.astype(str), W.station + '|unplaced')
codes, g = np.unique(grp, return_inverse=True); se = np.bincount(g, (pv - yv) ** 2, len(codes)); cnt = np.bincount(g, minlength=len(codes))
dr = rng.integers(0, len(codes), (1000, len(codes))); bs = np.sqrt(se[dr].sum(1) / cnt[dr].sum(1))
out = dict(model='HistGradientBoostingRegressor', sklearn=sklearn.__version__, features=100, n_train=int(len(yt)),
           settings=dict(learning_rate=0.1, max_iter=500, n_iter_used=int(m.n_iter_), max_leaf_nodes=31, min_samples_leaf=20,
                         early_stopping='10% of training mixtures', random_state=0),
           heldout_rmse=rmse(pv, yv), heldout_ci_block=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
           heldout_rmse_no_ship=rmse(pv[yv == 0], yv[yv == 0]), n_heldout=int(len(yv)),
           seconds=round(time.time() - t0, 1), peak_rss_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 1))
json.dump(out, open('results/hgb_baseline.json', 'w'), indent=1); print(json.dumps(out, indent=1))
