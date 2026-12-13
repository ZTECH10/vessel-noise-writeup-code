"""Deterministic vessel folds for the unseen-vessel experiment (PREREGISTRATION.md section 3). No model involved.

Vessel identity = VTUAD `hull_id`. The VTUAD v1.3.0 dataset card: the registry's MMSI column was removed and "a persistent
pseudonymous hull_id retains per-hull grouping for split isolation", so hull_id groups clips by MMSI. Candidates: the 487 typed
(counted) clips, lib_kind 0. The 22 type-0 clips (uncounted in B2ma) belong to 6 other hulls (overlap checked = 0).

Folds 0-3 (fold k trains with seed k):
  arm c  unheard vessels: a disjoint ~15% of vessels per fold, all their clips excluded from training. Hulls are sorted by
         (class, clips per vessel, random key) and dealt in blocks of 20 into slots [0,0,0,1,1,1,2,2,2,3,3,3, R x 8] (R = always
         trained), each block's slots shuffled: stratified by class and by clips per vessel. Among 200 random seeds the one
         with the most even clip counts across folds is used (smallest max |fold clips - mean|).
  arm b  unheard clips of heard vessels: among vessels that stay in training in fold k and have >= 2 clips, one clip each
         (never an AIS-flagged clip) is excluded, for at most floor(0.10 x that fold's remaining training clips) vessels,
         chosen at random.
  arm a  trained clips (everything else).
AIS flag: 17 typed clips with no AIS vessel within 4 km of the hydrophone during the clip (main repo
docs/results/ais_check_all.csv, mmsi_within_4km == 0, matched by path; hull ids agree for all 525 rows). They stay in training
(as in G3) and are excluded from the evaluation arms in the primary analysis; sensitivity analysis includes them.

Usage: python make_folds.py <prep.npz> <vtuad_index.csv> <out.json>
"""
import sys, json, numpy as np, pandas as pd

SEED0, NSEARCH, NFOLD, BLOCK, PER_FOLD, BCAP = 20261209, 200, 4, 20, 3, 0.10
AIS_FLAGGED = ['vessel/100', 'vessel/115', 'vessel/149', 'vessel/157', 'vessel/231', 'vessel/261', 'vessel/264', 'vessel/297',
               'vessel/299', 'vessel/300', 'vessel/339', 'vessel/355', 'vessel/394', 'vessel/442', 'vessel/443', 'vessel/484',
               'vessel/503']


def deal(g, seed):
    rng = np.random.default_rng(seed)
    order = g.assign(r=rng.random(len(g))).sort_values(['label', 'n', 'r']).index.to_list()
    slots = []
    for i in range(0, len(order), BLOCK):
        s = np.array([f for f in range(NFOLD) for _ in range(PER_FOLD)] + [-1] * (BLOCK - NFOLD * PER_FOLD))
        slots += list(rng.permutation(s))
    return dict(zip(order, slots[:len(order)]))


def main(prep, index, out):
    z = np.load(prep)
    kind, hull, key = z['lib_kind'], z['lib_hull'], z['lib_key']
    idx = pd.read_csv(index)
    assert (idx.key.to_numpy().astype(str) == key).all(), 'index order differs from prep.npz'
    assert not (set(hull[kind == 1]) & set(hull[kind == 0])), 'a type-0 hull also has typed clips'
    flagged = sorted(int(np.nonzero(key == k)[0][0]) for k in AIS_FLAGGED)
    assert all(kind[i] == 0 for i in flagged) and len(flagged) == 17
    d = pd.DataFrame(dict(i=np.arange(len(kind)), hull=hull, label=idx.label.to_numpy()))[kind == 0]
    g = d.groupby('hull').agg(n=('i', 'size'), label=('label', 'first'), nlab=('label', 'nunique'))
    assert (g.nlab == 1).all()
    best = None
    for s in range(SEED0, SEED0 + NSEARCH):
        a = deal(g, s)
        cl = np.array([sum(g.n[h] for h in g.index if a[h] == f) for f in range(NFOLD)])
        score = np.abs(cl - cl.mean()).max()
        if best is None or score < best[0]: best = (score, s, a)
    _, seed, slot = best
    clips_of = {h: sorted(int(i) for i in d.i[d.hull == h]) for h in g.index}
    rng = np.random.default_rng(seed + 1)
    folds = []
    for f in range(NFOLD):
        c_h = sorted(h for h in g.index if slot[h] == f)
        c_clips = sorted(i for h in c_h for i in clips_of[h])
        train_h = sorted(h for h in g.index if slot[h] != f)
        ntrain = sum(len(clips_of[h]) for h in train_h)
        elig = sorted(h for h in train_h if len(clips_of[h]) >= 2 and any(i not in flagged for i in clips_of[h]))
        cap = int(np.floor(BCAP * ntrain))
        b_h = sorted(rng.choice(elig, min(cap, len(elig)), replace=False))
        b_clip = {h: int(rng.choice([i for i in clips_of[h] if i not in flagged])) for h in b_h}
        excl = sorted(c_clips + list(b_clip.values()))
        folds.append(dict(fold=f, seed=f, c_hulls=c_h, c_clip_idx=c_clips, b_hulls=b_h, b_clip_idx=[b_clip[h] for h in b_h],
                          train_hulls=train_h, exclude_clip_idx=excl,
                          summary=dict(c_vessels=len(c_h), c_clips=len(c_clips), b_vessels=len(b_h), b_eligible=len(elig),
                                       b_cap=cap, trained_clips=int(len(d) - len(excl)), trained_vessels=len(train_h),
                                       c_by_class={lab: int(sum(g.label[h] == lab for h in c_h)) for lab in sorted(g.label.unique())},
                                       c_flagged_clips=int(sum(i in flagged for i in c_clips)))))
    o = dict(identity='hull_id (VTUAD pseudonymous per-MMSI id)', deal_seed=seed, folds=folds, ais_flagged_clip_idx=flagged,
             ais_flagged_keys=AIS_FLAGGED, class_of_hull={h: str(g.label[h]) for h in g.index},
             nclips_of_hull={h: int(g.n[h]) for h in g.index},
             summary=dict(typed_clips=int(len(d)), vessels=int(len(g)),
                          never_held_out_vessels=int(sum(v == -1 for v in slot.values())),
                          held_out_vessels_all_folds=int(sum(v >= 0 for v in slot.values()))))
    json.dump(o, open(out, 'w'), indent=1)
    print('deal seed', seed, json.dumps(o['summary']))
    for f in folds: print('fold', f['fold'], json.dumps(f['summary']))


if __name__ == '__main__':
    main(*sys.argv[1:4])
