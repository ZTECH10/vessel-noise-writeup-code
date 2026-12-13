"""Mac CPU smoke test (no training): every fold's held-out clips never appear in >= 10,000 active training passage draws.
Usage: python colab/smoke_test.py   (from vessel-writeup/)"""
import sys, os, json, time, numpy as np, torch
KIT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'kit')
sys.path.insert(0, KIT)
torch.set_num_threads(2)
from gen import Generator
from holdout import exclude_ids, apply_holdout

prep, folds = os.path.join(KIT, 'data', 'prep.npz'), os.path.join(KIT, 'data', 'folds.json')
F = json.load(open(folds))
out = {}
for f in range(len(F['folds'])):
    t0 = time.time()
    G = Generator(prep, 'B2ma', 'train', 'cpu', seed=1000 * f + 7)
    n_before = len(G.pass_idx)
    ex = exclude_ids(folds, f); n_after = apply_holdout(G, ex)
    drawn = []
    orig = G.render

    def rec(clip, active, ambient, _orig=orig):
        if not ambient:
            drawn.append(clip[active > 0].numpy())
        return _orig(clip, active, ambient)
    G.render = rec
    while sum(len(d) for d in drawn) < 10000:
        G.batch(1000)
    d = np.concatenate(drawn)
    hit = np.isin(d, ex).sum()
    out[f] = dict(pool_before=n_before, pool_after=n_after, excluded=len(ex), active_draws=int(len(d)),
                  distinct_clips_drawn=int(len(np.unique(d))), heldout_hits=int(hit), sec=round(time.time() - t0, 1))
    assert hit == 0, f'fold {f}: held-out clip drawn'
    assert n_before - n_after == len(ex)
    print('fold', f, out[f], flush=True)
    del G
print('PASS: no held-out clip in any fold\'s training draws')
