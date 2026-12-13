"""Light helpers for the round-2 checks: one recorder at a time (low memory), the same windows as scripts/01_infer_real.py,
the model-free proxy, and a small model runner."""
import glob, os
import numpy as np, pandas as pd, torch
from .sa_lib import COLS

NYQ_BANDS = {12000: [23, 24]}            # bands whose one-third-octave edges reach above Nyquist (6.3 kHz straddles 6 kHz)


def rate_of(recorder):
    try: return int(recorder.rsplit('.', 1)[1])
    except Exception: return None


def blank_above_nyquist(X, recorder):
    """Blank bands that cannot hold acoustic energy for this recorder's sample rate (in place on a copy)."""
    b = NYQ_BANDS.get(rate_of(recorder))
    if b:
        X = X.copy(); X[..., b] = np.nan
    return X


def iter_recorders(data_dir, stations=None, recorders=None):
    """Same grids as wu.sa_lib.load_grids, one recorder at a time."""
    for f in sorted(glob.glob(data_dir.rstrip('/') + '/acoustics/*.parquet')):
        st = os.path.basename(f)[:-8]
        if stations and st not in stations: continue
        d = pd.read_parquet(f, columns=['recorder', 't', 'file_kind'] + COLS)
        for rec, g in d.groupby('recorder'):
            if recorders and rec not in recorders: continue
            g = g.copy(); g['m'] = g.t.dt.floor('min'); g = g.drop_duplicates('m', keep='first').set_index('m').sort_index()
            bad = (g.file_kind != 'MinRes') | (g[COLS] < 20).any(axis=1) | (g[COLS] > 160).any(axis=1)
            idx = pd.date_range(g.index.min(), g.index.max(), freq='min')
            yield dict(station=st, recorder=rec, t0=idx[0], X=g[COLS].reindex(idx).to_numpy(np.float32),
                       bad=bad.reindex(idx, fill_value=False).to_numpy())
        del d


def window_keep(X, bad, min_obs=5):
    """Non-overlapping 15-minute windows exactly as scripts/01_infer_real.py chooses them."""
    obs = np.isfinite(X[:, 0]).astype(np.int32); b = bad.astype(np.int32)
    c = np.convolve(obs, np.ones(15, int), 'valid'); cb = np.convolve(b, np.ones(15, int), 'valid')
    starts = np.nonzero((c >= min_obs) & (cb == 0) & (obs[:len(c)] == 1))[0]
    keep, last = [], -15
    for s in starts:
        if s >= last + 15: keep.append(s); last = s
    return np.array(keep, int)


def stack(X, keep):
    return np.stack([X[s:s + 15] for s in keep]) if len(keep) else np.zeros((0, 15, 25), np.float32)


def broadband(W):
    """Broadband level per minute (dB of summed band energy over finite bands); NaN for missing minutes."""
    E = np.where(np.isfinite(W), 10 ** (W.astype(np.float64) / 10), 0.0).sum(-1)
    return np.where(np.isfinite(W[..., 0]), 10 * np.log10(np.maximum(E, 1e-30)), np.nan)


def proxy(W, rise_db=3.0):
    """Model-free passage-like rise (fresh DESIGN fact 6): >= 2 consecutive observed minutes > 3 dB above the window's median
    broadband minute level."""
    L = broadband(W)
    med = np.nanmedian(L, axis=1, keepdims=True)
    up = L > med + rise_db                                       # NaN compares False
    return (up[:, 1:] & up[:, :-1]).any(1)


def load_models(runs, device, n=None):
    from .model import build
    ms = []
    for r in runs[:n] if n else runs:
        ck = torch.load(os.path.join(r, 'model.pt'), map_location='cpu', weights_only=False)
        m = build(ck['args']['model']); m.load_state_dict(ck['model']); m.eval().to(device); ms.append(m)
    return ms


def run_models(models, W, device, batch=2048):
    """Per-model share and evidence, shape (models, n)."""
    from .model import predict
    S, P = [], []
    for i in range(0, len(W), batch):
        t = torch.from_numpy(np.ascontiguousarray(W[i:i + batch], dtype=np.float32)).to(device)
        with torch.no_grad():
            o = [predict(m, t) for m in models]
        S.append(torch.stack([q[0] for q in o]).float().cpu().numpy()); P.append(torch.stack([q[1] for q in o]).float().cpu().numpy())
    if not S: return np.zeros((len(models), 0)), np.zeros((len(models), 0))
    return np.concatenate(S, 1), np.concatenate(P, 1)


def day_boot_ratio(num, den, groups, n=1000, seed=0, min_clusters=5):
    """Ratio sum(num)/sum(den) with a bootstrap over clusters; no interval below min_clusters."""
    rng = np.random.default_rng(seed)
    codes, g = np.unique(groups, return_inverse=True); k = len(codes)
    a, b = np.bincount(g, num, k), np.bincount(g, den, k)
    est = a.sum() / b.sum() if b.sum() else np.nan
    if k < min_clusters: return float(est), None, None, k
    d = rng.integers(0, k, (n, k)); v = a[d].sum(1) / np.maximum(b[d].sum(1), 1e-30)
    return float(est), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)), k


def match_controls(D, k=5, seed=0):
    """Matched controls for each passage-like event (evidence > .5, >= 5 observed minutes), the rule of
    scripts/06_passage_shape.py: same station and recorder, same hour of day, another day, evidence < .5, observed minutes
    within +-2. Returns a DataFrame of (event index, control index) into D."""
    rng = np.random.default_rng(seed)
    D = D.reset_index(drop=True)
    hour, date = D.t_start.dt.hour, D.t_start.dt.normalize()
    pairs = []
    for i in D.index[(D.evidence > .5) & (D.n_obs >= 5)]:
        r = D.loc[i]
        c = D.index[(D.station == r.station) & (D.recorder == r.recorder) & (hour == hour[i]) & (date != date[i])
                    & (D.evidence < .5) & ((D.n_obs - r.n_obs).abs() <= 2) & (D.n_obs >= 5)]
        for j in rng.choice(c.to_numpy(), min(k, len(c)), replace=False): pairs.append((i, j))
    return pd.DataFrame(pairs, columns=['ev', 'ctl'])
