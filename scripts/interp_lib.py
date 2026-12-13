"""Shared helpers for the interpretability checks (scripts/40_level_shape.py, scripts/41_minute_occlusion.py; PREREG_INTERP.md).

- infer(): the 8-model ensemble with the flip averaging of wu.model.predict, returning the per-cell passage fraction f as well
  as the window share and evidence. The window share is linear in f for fixed energy weights, so
  share = sum(f_ens * E) / sum(E) with f_ens = mean over models of (f + flipped f of the reversed window) / 2.
- fresh_heldout(): fresh held-out mixtures from pipeline/gen.py (held-out blocks only) that keep each cell's added-passage
  fraction and the first passage's vessel (hull) id, which val_B2.npz does not store.
- real_events(): the 690 real windows with evidence > 0.5, loaded as in scripts/20_event_bands.py (cached under work/,
  which is not shipped because it holds South African levels).
- boot(): cluster bootstrap of grouped means.
"""
import os, sys
import numpy as np, pandas as pd, torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)
from wu.model import feats_for                                                        # noqa: E402
from wu.realwin import iter_recorders, window_keep, stack, blank_above_nyquist, load_models   # noqa: E402,F401

CENTRES = 10.0 ** (1.5 + 0.1 * np.arange(25))                                         # band centre frequencies (Hz)


def default_runs():
    """The 8 G3 weight folders: weights/G3_s* (README), else $G3_RUNS/G3_s* (e.g. the training output folder work/runs)."""
    for base in [os.path.join(ROOT, 'weights')] + ([os.environ['G3_RUNS']] if os.environ.get('G3_RUNS') else []):
        runs = [os.path.join(base, f'G3_s{s}') for s in range(2, 10)]
        if all(os.path.exists(os.path.join(r, 'model.pt')) for r in runs): return runs
    raise SystemExit('weights not found: pass --runs')


def energy(X):
    """Relative cell energy (float64), 0 where missing. Ratios do not depend on the reference level."""
    X = np.asarray(X, np.float64)
    ref = np.nanmedian(X.reshape(len(X), -1), axis=1)[:, None, None]
    return np.where(np.isfinite(X), 10 ** ((X - ref) / 10), 0.0)


def share(F, E):
    return (F * E).sum((1, 2)) / np.maximum(E.sum((1, 2)), 1e-300)


@torch.no_grad()
def infer(models, X, device, bs=512):
    """Ensemble per-cell fraction F (n,15,25) float32, share S (n,) and evidence P (n,), flip-averaged per model."""
    Fs, Ss, Ps = [], [], []
    for i in range(0, len(X), bs):
        t = torch.from_numpy(np.ascontiguousarray(X[i:i + bs], dtype=np.float32)).to(device)
        f_sum, s_sum, p_sum = 0, 0, 0
        for m in models:
            feats = feats_for(m)
            X1, E1, _ = feats(t); f1, p1 = m(X1)
            X2, E2, _ = feats(t.flip(1)); f2, p2 = m(X2)
            f = 0.5 * (f1.float() + f2.float().flip(1))
            s = (f * E1).sum((1, 2)) / E1.sum((1, 2)).clamp(min=1e-30)
            f_sum = f_sum + f; s_sum = s_sum + s; p_sum = p_sum + torch.sigmoid(0.5 * (p1.float() + p2.float()))
        k = len(models)
        Fs.append((f_sum / k).cpu().numpy()); Ss.append((s_sum / k).cpu().numpy()); Ps.append((p_sum / k).cpu().numpy())
    if device == 'mps': torch.mps.empty_cache()
    return np.concatenate(Fs), np.concatenate(Ss).astype(np.float64), np.concatenate(Ps).astype(np.float64)


def fresh_heldout(n, seed, overrides=None, full_only=False, recipe='B2', prep=None):
    """Fresh held-out mixtures (pipeline/gen.py, split 'val' = held-out blocks only, CPU). Returns dict with dB, share, fcell,
    present, wtype, station and hull (vessel id of the first added passage; '' if none)."""
    sys.path.insert(0, os.path.join(ROOT, 'pipeline'))
    from gen import Generator
    prep = prep or os.path.join(ROOT, 'work', 'data', 'prep.npz')
    hull_of = np.load(prep)['lib_hull']
    G = Generator(prep, recipe, 'val', 'cpu', seed=seed, overrides=overrides)
    rec, orig = [], G.render

    def render(clip, active, ambient):                       # record the passage clips drawn for each batch
        if not ambient: rec.append(clip.clone())
        return orig(clip, active, ambient)
    G.render = render
    out, got = {k: [] for k in ('dB', 'share', 'fcell', 'present', 'wtype', 'station', 'hull')}, 0
    while got < n:
        rec.clear(); b = G.batch(1024)
        dB = b['dB'].numpy(); keep = np.ones(len(dB), bool)
        if full_only: keep &= np.isfinite(dB).any(2).all(1)
        hull = np.where(b['wtype'].numpy() >= 2, hull_of[rec[0].numpy()], '')
        for k in ('dB', 'share', 'fcell', 'present', 'wtype', 'station'): out[k].append(b[k].numpy()[keep])
        out['hull'].append(hull[keep]); got += int(keep.sum())
    del G
    return {k: np.concatenate(v)[:n] for k, v in out.items()}


def real_events(data, cache=os.path.join(ROOT, 'work', 'interp_real_events.npz')):
    """The real windows with evidence > 0.5, parquet order, bands above Nyquist blanked. Returns (W, meta DataFrame)."""
    D = pd.read_parquet(os.path.join(ROOT, 'results', 'real_windows_G3.parquet'))
    E = D[D.evidence > .5].reset_index(drop=True)
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        if len(z['W']) == len(E): return z['W'], E
    Ws = [None] * len(E)
    for gr in iter_recorders(data, stations=set(E.station)):
        e = E[(E.station == gr['station']) & (E.recorder == gr['recorder'])]
        if e.empty: continue
        keep = window_keep(gr['X'], gr['bad']); ts = gr['t0'] + pd.to_timedelta(keep, unit='min')
        pos = pd.Series(np.arange(len(ts)), index=ts).loc[e.t_start].to_numpy()
        Wr = blank_above_nyquist(stack(gr['X'], keep[pos]), gr['recorder'])
        for j, i in enumerate(e.index): Ws[i] = Wr[j]
    assert all(w is not None for w in Ws), 'some detections not found in the data'
    W = np.stack(Ws).astype(np.float32)
    os.makedirs(os.path.dirname(cache), exist_ok=True); np.savez(cache, W=W)
    return W, E


def clusters_of(labels):
    """Integer cluster ids; empty labels ('' = window without a passage) become their own cluster."""
    labels = np.asarray(labels).astype(str).copy()
    empty = labels == ''
    labels[empty] = np.char.add('w', np.nonzero(empty)[0].astype(str))
    return np.unique(labels, return_inverse=True)[1]


def boot(values, masks, clusters, n_boot=1000, seed=0):
    """Means of each value column over each mask with a cluster bootstrap.
    values: (n, V) per-row values; masks: (n, G) bool; clusters: (n,) ints. Returns est (V, G) and resampled means (B, V, G)."""
    values = np.asarray(values, np.float64); masks = np.asarray(masks, np.float64)
    if values.ndim == 1: values = values[:, None]
    if masks.ndim == 1: masks = masks[:, None]
    V, Gm = values.shape[1], masks.shape[1]
    C = int(clusters.max()) + 1
    num = np.zeros((C, V, Gm)); den = np.zeros((C, Gm))
    vm = np.nan_to_num(values)[:, :, None] * masks[:, None, :]
    np.add.at(num, clusters, vm); np.add.at(den, clusters, masks)
    est = num.sum(0) / np.maximum(den.sum(0), 1e-300)[None]
    rng = np.random.default_rng(seed)
    w = rng.multinomial(C, np.full(C, 1.0 / C), size=n_boot).astype(np.float64)        # (B, C) cluster counts
    bn = np.einsum('bc,cvg->bvg', w, num); bd = w @ den
    return est, bn / np.maximum(bd, 1e-300)[:, None, :]


def ci(b):
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def triple(est, b):
    """[estimate, lower, upper] rounded for the JSON."""
    lo, hi = ci(b)
    return [round(float(est), 6), round(lo, 6), round(hi, 6)]
