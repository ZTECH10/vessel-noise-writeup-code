"""Remove a fold's held-out clips from a Generator's counted-passage pool (used by train.py and eval_unseen.py's gate).
gen.py itself is unchanged: after Generator(...) is built, pass_idx / pass_len are filtered in place.

Dose-response (PREREGISTRATION_DOSE.md): vessel_frac in {1.0, 0.5, 0.25} keeps a nested, class-stratified subset of the fold's
training vessels (25% within 50%); every clip of a dropped vessel is excluded too. The fold's arm-c / arm-b exclusions are kept."""
import json, numpy as np, torch

DOSE_LEVELS = (0.5, 0.25)          # nested chain: 100% -> 50% -> 25%
DOSE_SEED, DOSE_SEARCH = 20261210, 200


def _quota(classes, counts_full, frac, avail, rng):
    """Per-class quota: floor(frac * n_full) + largest-remainder slots to reach round(frac * total), capped by availability."""
    total = int(np.floor(frac * sum(counts_full.values()) + 0.5))      # round half up (25% of 146 -> 37)
    q = {c: min(int(np.floor(frac * counts_full[c])), avail[c]) for c in classes}
    rem = sorted(classes, key=lambda c: (-(frac * counts_full[c] - np.floor(frac * counts_full[c])), rng.random()))
    i = 0
    while sum(q.values()) < total and i < 10 * len(rem):
        c = rem[i % len(rem)]
        if q[c] < avail[c]: q[c] += 1
        i += 1
    return q


def _draw(train_hulls, cls, seed):
    rng = np.random.default_rng(seed)
    classes = sorted({cls[h] for h in train_hulls})
    full = {c: sum(cls[h] == c for h in train_hulls) for c in classes}
    sets, cur = {1.0: sorted(train_hulls)}, sorted(train_hulls)
    for f in DOSE_LEVELS:
        avail = {c: [h for h in cur if cls[h] == c] for c in classes}
        q = _quota(classes, full, f, {c: len(v) for c, v in avail.items()}, rng)
        cur = sorted(str(h) for c in classes for h in (rng.choice(avail[c], q[c], replace=False) if q[c] else []))
        sets[f] = cur
    return sets


def dose_sets(H, fold):
    """Deterministic nested subsets {1.0, 0.5, 0.25} of the fold's training hulls; the seed of DOSE_SEARCH draws whose
    trained-clip fractions are closest to 0.5 / 0.25 is used. Returns (sets, chosen_seed, trained_clip_counts)."""
    F = H['folds'][fold]; cls = H['class_of_hull']; n = H['nclips_of_hull']
    b = set(F['b_hulls'])
    clips = lambda hs: sum(n[h] - (1 if h in b else 0) for h in hs)           # trained clips (b clip excluded)
    best = None
    for s in range(DOSE_SEED, DOSE_SEED + DOSE_SEARCH):
        sets = _draw(F['train_hulls'], cls, s)
        c = {f: clips(v) for f, v in sets.items()}
        score = abs(c[0.5] / c[1.0] - 0.5) + abs(c[0.25] / c[1.0] - 0.25)
        if best is None or score < best[0]: best = (score, s, sets, c)
    _, s, sets, c = best
    assert set(sets[0.25]) <= set(sets[0.5]) <= set(sets[1.0])
    return sets, s, c


def exclude_ids(path, fold):
    H = json.load(open(path))
    return sorted(H['folds'][fold]['exclude_clip_idx'] if 'folds' in H else H['exclude_clip_idx'])


def with_lib_hull(path, prep):
    """folds.json content plus the library's hull per clip (needed to drop whole vessels)."""
    H = json.load(open(path))
    z = np.load(prep); kind = z['lib_kind']; hull = z['lib_hull']
    H['_lib_hull'] = [str(h) if k == 0 else '' for h, k in zip(hull, kind)]
    return H


def exclude_ids_dose(path, prep, fold, vessel_frac):
    H = with_lib_hull(path, prep)
    F = H['folds'][fold]
    ex = set(F['exclude_clip_idx'])
    if vessel_frac < 1.0:
        assert vessel_frac in DOSE_LEVELS, f'vessel_frac must be one of 1.0, {DOSE_LEVELS}'
        sets, _, _ = dose_sets(H, fold)
        dropped = set(F['train_hulls']) - set(sets[vessel_frac])
        ex |= {i for i, h in enumerate(H['_lib_hull']) if h in dropped}
    return sorted(ex)


def apply_holdout(G, excluded):
    ex = torch.tensor(sorted(excluded), device=G.pass_idx.device, dtype=G.pass_idx.dtype)
    keep = ~torch.isin(G.pass_idx, ex)
    G.pass_idx = G.pass_idx[keep]; G.pass_len = G.pass_len[keep]
    assert not torch.isin(G.pass_idx, ex).any()
    assert not torch.isin(G.amb_idx, ex).any(), 'a held-out clip is in the uncounted pool'
    return int(keep.sum())
