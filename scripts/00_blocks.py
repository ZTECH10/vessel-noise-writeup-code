"""Which South African time was held out from training, and which held-out windows we scored.

1. Rebuilds the training pipeline's split (pipeline/prep_data.py): each recorder's clock is cut into 9-day blocks; about 15%
   of the blocks holding at least one day of records are held out (seeded, 20261122), and station 10 Sea Point is held out
   entirely. Output: results/blocks.csv (one row per recorder block).
2. Optional check against the pipeline's own output (--prep work/data/prep.npz): every held-out training start must fall
   in a held-out block and every training start in a training block.
3. Optional (--val data/val_B2.npz): finds the recorder and start minute of each held-out test window by matching its
   untouched minutes (no added sound, so equal to the real record at 0.1 dB) against the held-out records.
   Output: results/heldout_windows.csv (window index, station, recorder, start, block, minutes matched).

Usage: python scripts/00_blocks.py --data $SA [--prep work/data/prep.npz] [--val data/val_B2.npz]
"""
import argparse, glob, os, sys
from collections import defaultdict
import numpy as np, pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from wu.sa_lib import COLS

BLOCK, VAL_FRAC, SEED, VAL_STATIONS = 9 * 1440, 0.15, 20261122, {'10_Sea_Point'}
ap = argparse.ArgumentParser()
ap.add_argument('--data', required=True); ap.add_argument('--prep', default=None); ap.add_argument('--val', default=None)
ap.add_argument('--out_dir', default='results')
a = ap.parse_args()

rng = np.random.default_rng(SEED)
recs, rows_val = [], []           # per recorder metadata; held-out rows for matching
map_off = 0
for f in sorted(glob.glob(a.data.rstrip('/') + '/acoustics/*.parquet')):
    st = os.path.basename(f)[:-8]
    d = pd.read_parquet(f, columns=['recorder', 't'] + (COLS if a.val else []))
    for rec, g in d.groupby('recorder'):
        g = g.copy(); g['m'] = g.t.dt.floor('min'); g = g.sort_values('t').drop_duplicates('m', keep='first')
        t0 = g.m.min(); mi = ((g.m - t0).dt.total_seconds() // 60).astype(np.int64).to_numpy()
        n_clock = int(mi.max()) + 1; nb = int(np.ceil(n_clock / BLOCK)); isval = np.zeros(nb, bool)
        if st in VAL_STATIONS:
            isval[:] = True
        else:
            filled = np.nonzero(np.bincount(mi // BLOCK, minlength=nb) >= 1440)[0]
            if len(filled) >= 3:
                isval[rng.choice(filled, max(1, int(round(VAL_FRAC * len(filled)))), replace=False)] = True
        ri = len(recs)
        recs.append(dict(station=st, recorder=rec, t0=t0, n_clock=n_clock, map_off=map_off, isval=isval,
                         rows_per_block=np.bincount(mi // BLOCK, minlength=nb)))
        map_off += n_clock
        if a.val:
            keep = isval[mi // BLOCK]
            rows_val.append((ri, mi[keep], np.round(g[COLS].to_numpy(np.float64)[keep] * 10).astype(np.int16)))

B = pd.DataFrame([dict(station=r['station'], recorder=r['recorder'], block=b, start=r['t0'] + pd.Timedelta(minutes=b * BLOCK),
                       records=int(r['rows_per_block'][b]), held_out=bool(r['isval'][b]))
                  for r in recs for b in range(len(r['isval']))])
os.makedirs(a.out_dir, exist_ok=True); B.to_csv(f'{a.out_dir}/blocks.csv', index=False)
print('blocks', len(B), 'held out', int(B.held_out.sum()), '| records held out %.1f%%' % (100 * B.records[B.held_out].sum() / B.records.sum()))

if a.prep:
    z = np.load(a.prep, allow_pickle=True)
    assert list(z['recorders']) == [r['recorder'] for r in recs], 'recorder order differs from the pipeline'
    offs = np.array([r['map_off'] for r in recs])
    for split, want in (('val', True), ('train', False)):
        s, ri = z[f'starts_{split}_5'], z[f'startrec_{split}_5']
        blk = (s - offs[ri]) // BLOCK
        got = np.array([recs[i]['isval'][b] for i, b in zip(ri, blk)])
        print(f'check {split}: {len(s):,} pipeline starts, {(got == want).mean():.6f} in the expected blocks')
        assert (got == want).all()

if a.val:
    key = defaultdict(list)
    for ri, mi, Xr in rows_val:
        for m, x in zip(mi, Xr[:, :15]):
            key[x.tobytes()].append((ri, int(m)))
    v = np.load(a.val, allow_pickle=True); X = v['dB']; vst = v['station']
    stations = sorted({r['station'] for r in recs})
    out = []
    for w in range(len(X)):
        votes = defaultdict(int)
        for j in range(15):
            x = X[w, j, :15]
            if not np.isfinite(x).all(): continue
            for ri, m in key.get(np.round(x.astype(np.float64) * 10).astype(np.int16).tobytes(), []):
                if stations.index(recs[ri]['station']) != vst[w]: continue
                votes[(ri, m - j, 0)] += 1; votes[(ri, m - (14 - j), 1)] += 1
        if votes:
            (ri, s0, rev), n = max(votes.items(), key=lambda kv: kv[1])
            r = recs[ri]
            out.append(dict(window=w, station=r['station'], recorder=r['recorder'], start=r['t0'] + pd.Timedelta(minutes=int(s0)),
                            block=int(s0 // BLOCK), held_out_block=bool(r['isval'][s0 // BLOCK]), minutes_matched=int(n),
                            reversed=int(rev)))
        else:
            out.append(dict(window=w, station=stations[int(vst[w])], recorder='', start=pd.NaT, block=-1, held_out_block=False,
                            minutes_matched=0, reversed=-1))
    W = pd.DataFrame(out); W.to_csv(f'{a.out_dir}/heldout_windows.csv', index=False)
    ok = W.minutes_matched > 0
    print(f'held-out windows identified: {ok.mean():.4f} ({ok.sum():,} of {len(W):,}); all in held-out blocks: {W.held_out_block[ok].all()}; '
          f'>= 2 minutes matched: {(W.minutes_matched >= 2).mean():.4f}; distinct blocks: {W[ok].groupby(["recorder", "block"]).ngroups}')
