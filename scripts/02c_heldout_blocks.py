"""Held-out scores with honest intervals, a tuned energy baseline, and how often the evidence score finds a ship.

1. Intervals that respect repeated observations: windows cut from the same stretch of recording are not independent, so we
   resample whole 9-day blocks (Table 1) and whole recording days (per station, Figure 2) instead of single windows.
   Block and day come from results/heldout_windows.csv (scripts/00_blocks.py). The ~10% of windows whose every minute
   carries added sound cannot be placed; each station's unplaced windows form one extra cluster.
2. A fair received-energy baseline: the floor percentile and the threshold are TUNED ON MIXTURES BUILT ONLY FROM TRAINING
   BLOCKS (pipeline generator, split 'train'), then scored once on the held-out set. The code asserts that no background
   of the tuning set comes from a held-out block.
3. Evidence score as a detector: share of windows with an added ship where evidence > 0.5, by true share; false alarms
   where no ship was added.

Usage: python scripts/02c_heldout_blocks.py --val data/val_B2.npz --preds results/heldout_preds.npz --prep work/data/prep.npz
       [--n_tune 20000] [--quick]
Output: results/heldout_blocks.json
"""
import argparse, json, os, sys
import numpy as np, pandas as pd, torch

ROOT = os.path.join(os.path.dirname(__file__), '..')
sys.path.insert(0, os.path.join(ROOT, 'pipeline'))
ap = argparse.ArgumentParser()
ap.add_argument('--val', required=True); ap.add_argument('--preds', required=True); ap.add_argument('--prep', required=True)
ap.add_argument('--windows', default='results/heldout_windows.csv'); ap.add_argument('--out', default='results/heldout_blocks.json')
ap.add_argument('--n_tune', type=int, default=20000); ap.add_argument('--n_boot', type=int, default=1000)
ap.add_argument('--quick', action='store_true', help='4,096 tuning windows and 200 resamples (about 1 min, < 1 GB)')
a = ap.parse_args()
if a.quick: a.n_tune, a.n_boot = 4096, 200
torch.set_num_threads(int(os.environ.get('NT', 2)))
rng = np.random.default_rng(0)

# ---------- baselines (no model) ----------
def floor_share(X, pct):
    E = 10 ** (X.astype(np.float64) / 10); obs = np.isfinite(E)
    q = np.nanpercentile(np.where(obs, E, np.nan), pct, axis=1, keepdims=True)
    return np.where(obs, np.clip(E - q, 0, None), 0).sum((1, 2)) / np.maximum(np.where(obs, E, 0).sum((1, 2)), 1e-30)

def thresh_share(X, T):
    X = X.astype(np.float64); obs = np.isfinite(X); E = np.where(obs, 10 ** (X / 10), 0.0)
    med = np.nanmedian(np.where(obs, X, np.nan), axis=1, keepdims=True)
    return (E * (obs & (X >= med + T))).sum((1, 2)) / np.maximum(E.sum((1, 2)), 1e-30)

rmse = lambda p, t: float(np.sqrt(np.mean((np.clip(p, 0, 1) - t) ** 2)))

# ---------- tuning set from TRAINING blocks only ----------
from gen import Generator
z = np.load(a.prep, allow_pickle=True)
G = Generator(a.prep, 'B2', 'train', 'cpu', seed=7)
pool = G.starts.cpu().numpy()
assert np.isin(pool, z['starts_train_5']).all() and not np.isin(pool, z['starts_val_5']).any(), 'tuning backgrounds must come from training blocks'
parts = [G.batch(4096) for _ in range((a.n_tune + 4095) // 4096)]
Xt = torch.cat([p['dB'] for p in parts])[:a.n_tune].numpy(); yt = torch.cat([p['share'] for p in parts])[:a.n_tune].numpy().astype(np.float64)
del G, parts
PCTS, TS = [0, 1, 2, 5, 10, 15, 20, 30, 40, 50, 60, 70, 80, 90], list(range(0, 31))
tune_floor = {p: rmse(floor_share(Xt, p), yt) for p in PCTS}
tune_thr = {T: rmse(thresh_share(Xt, T), yt) for T in TS}
best_p = min(tune_floor, key=tune_floor.get); best_T = min(tune_thr, key=tune_thr.get)
print('tuned on training blocks: floor percentile', best_p, round(tune_floor[best_p], 4), '| threshold', best_T, 'dB', round(tune_thr[best_T], 4))

# ---------- held-out predictions ----------
v = np.load(a.val, allow_pickle=True); X = v['dB']
P = np.load(a.preds); S, EV, y, present = P['share'], P['evidence'], P['y'].astype(np.float64), P['present']
assert np.allclose(y, v['share']), 'predictions and held-out set do not match'
ens, evid = S.mean(0), EV.mean(0)
methods = {'ensemble (8 models)': ens, 'one model': S[0], 'baseline: energy above floor (10th percentile)': floor_share(X, 10)}
for T in (3, 6, 10): methods[f'baseline: threshold {T} dB'] = thresh_share(X, T)
methods[f'baseline: floor tuned on training blocks ({best_p}th percentile)'] = floor_share(X, best_p)
thr_t = thresh_share(X, best_T); methods[f'baseline: threshold tuned on training blocks ({best_T} dB)'] = thr_t
methods[f'baseline: constant {y.mean():.3f}'] = np.full_like(y, y.mean())
methods['baseline: zero'] = np.zeros_like(y)

# ---------- clusters ----------
W = pd.read_csv(a.windows, parse_dates=['start']).sort_values('window')
assert len(W) == len(y)
placed = W.minutes_matched > 0
rk = W.station + '|' + W.recorder                 # one recorder unit can serve two stations
blk = np.where(placed, rk + '|' + W.block.astype(str), W.station + '|unplaced')
day = np.where(placed, rk + '|' + W.start.dt.strftime('%Y-%m-%d'), W.station + '|unplaced')

def cluster_ci(p, t, groups, n):
    codes, g = np.unique(groups, return_inverse=True); k = len(codes)
    se = np.bincount(g, (np.clip(p, 0, 1) - t) ** 2, k); cnt = np.bincount(g, minlength=k)
    draw = rng.integers(0, k, (n, k))
    vals = np.sqrt(se[draw].sum(1) / cnt[draw].sum(1))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]

def window_ci(p, t, n):
    idx = rng.integers(0, len(t), (n, len(t))); vals = np.sqrt(((np.clip(p, 0, 1)[idx] - t[idx]) ** 2).mean(1))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]

out = dict(n=int(len(y)), placed=int(placed.sum()), n_blocks=int(len(np.unique(blk[placed]))), n_days=int(len(np.unique(day[placed]))),
           tuning=dict(n=int(len(yt)), source='mixtures from training blocks only (pipeline split "train", recipe B2, seed 7)',
                       floor_percentile_rmse=tune_floor, threshold_db_rmse=tune_thr, best_floor_percentile=best_p, best_threshold_db=best_T))
out['overall'] = {k: dict(rmse=rmse(p, y), ci_window=window_ci(p, y, a.n_boot), ci_block=cluster_ci(p, y, blk, a.n_boot),
                          rmse_no_ship=rmse(p[y == 0], y[y == 0])) for k, p in methods.items()}
STN = W.station.to_numpy()
out['by_station'] = {}
for s in sorted(np.unique(STN)):
    k = STN == s
    out['by_station'][s] = dict(n=int(k.sum()), days=int(len(np.unique(day[k & placed]))), blocks=int(len(np.unique(blk[k & placed]))),
                                ens=rmse(ens[k], y[k]), ci_day=cluster_ci(ens[k], y[k], day[k], a.n_boot),
                                ci_window=window_ci(ens[k], y[k], a.n_boot), zero=rmse(np.zeros(k.sum()), y[k]),
                                floor10=rmse(methods['baseline: energy above floor (10th percentile)'][k], y[k]),
                                thr_tuned=rmse(thr_t[k], y[k]))
bins_s = [(-1, 0), (0, .05), (.05, .2), (.2, .5), (.5, 1.01)]
out['by_share_bin'] = {}
for lo, hi in bins_s:
    k = (y > lo) & (y <= hi)
    out['by_share_bin']['none' if hi == 0 else f'{lo}-{min(hi, 1)}'] = dict(n=int(k.sum()), ens=rmse(ens[k], y[k]),
        floor10=rmse(methods['baseline: energy above floor (10th percentile)'][k], y[k]), thr_tuned=rmse(thr_t[k], y[k]))
# evidence score as a detector (ship clips shared with training; backgrounds held out)
ship = present > 0
bins = [(0, .01), (.01, .05), (.05, .2), (.2, 1.01)]
out['evidence_hit_rate'] = {f'{lo}-{min(hi, 1)}': dict(n=int((ship & (y > lo) & (y <= hi)).sum()),
                                                       hit=float((evid[ship & (y > lo) & (y <= hi)] > .5).mean()))
                            for lo, hi in bins}
out['evidence_hit_rate']['all ships'] = dict(n=int(ship.sum()), hit=float((evid[ship] > .5).mean()))
out['evidence_false_alarm_no_ship'] = dict(n=int((~ship).sum()), rate=float((evid[~ship] > .5).mean()))

# sanity checks
e = out['overall']['ensemble (8 models)']
wid = lambda c: c[1] - c[0]
assert wid(e['ci_block']) >= wid(e['ci_window']), 'block interval should not be narrower than window interval'
os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True); json.dump(out, open(a.out, 'w'), indent=1)
for k, r in out['overall'].items():
    print(f"{k:58s} {r['rmse']:.4f}  window {r['ci_window'][0]:.4f}-{r['ci_window'][1]:.4f}  block {r['ci_block'][0]:.4f}-{r['ci_block'][1]:.4f}  no-ship {r['rmse_no_ship']:.3f}")
print('placed', out['placed'], 'blocks', out['n_blocks'], 'days', out['n_days'])
print(json.dumps(out['evidence_hit_rate']), out['evidence_false_alarm_no_ship'])
for s, r in out['by_station'].items(): print(s, r['n'], r['days'], r['blocks'], round(r['ens'], 4), np.round(r['ci_day'], 4), np.round(r['ci_window'], 4))
