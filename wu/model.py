"""Features and models (DESIGN.md §7). Input: dB grid (B,15,25) with NaN for missing cells.
Output: per-cell passage fraction f in [0,1] and a presence logit; window share = sum(f*E)/sum(E) over observed cells.
"""
import torch, torch.nn as nn, torch.nn.functional as F

_u = torch.linspace(-1, 1, 25)
_P = torch.stack([torch.ones(25), _u, _u ** 2 - 1 / 3], 1)       # level, tilt, curvature


def features(dB):
    with torch.autocast(device_type=dB.device.type, enabled=False):
        return _features(dB.float())


def _features(dB):
    M = torch.isfinite(dB)
    Mf = M.float()
    B = dB.shape[0]
    ref = torch.nanmedian(dB.reshape(B, -1), dim=1).values[:, None, None]
    d = torch.where(M, dB - ref, torch.zeros((), device=dB.device))
    E = torch.where(M, 10 ** (d / 10), torch.zeros((), device=dB.device))
    x0 = d / 10
    # fingerprint view: remove per-minute level/tilt/curvature (masked least squares) -> invariant to a smooth channel
    P = _P.to(dB.device)
    W = Mf                                                            # (B,15,25)
    A = torch.einsum('btf,fi,fj->btij', W, P, P) + 1e-3 * torch.eye(3, device=dB.device)
    rhs = torch.einsum('btf,fi->bti', W * d, P)
    beta = torch.linalg.solve(A, rhs.unsqueeze(-1)).squeeze(-1)       # (B,15,3)
    x1 = torch.where(M, (d - torch.einsum('bti,fi->btf', beta, P)) / 3, torch.zeros((), device=dB.device))
    # temporal anomaly per band
    med_t = torch.nanmedian(torch.where(M, dB, torch.full((), float('nan'), device=dB.device)), dim=1, keepdim=True).values
    x2 = torch.where(M, (dB - med_t) / 10, torch.zeros((), device=dB.device))
    x2 = torch.nan_to_num(x2)
    X = torch.stack([x0, x1, x2, Mf], 1)                             # (B,4,15,25)
    return X, E, M


class MinuteTransformer(nn.Module):
    def __init__(self, d=256, layers=6, heads=8, ff=1024):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(100, d), nn.GELU(), nn.Linear(d, d))
        self.pos = nn.Parameter(torch.zeros(1, 15, d))
        self.miss = nn.Parameter(torch.zeros(d))
        enc = nn.TransformerEncoderLayer(d, heads, ff, dropout=0.0, batch_first=True, norm_first=True, activation='gelu')
        self.enc = nn.TransformerEncoder(enc, layers)
        self.norm = nn.LayerNorm(d)
        self.cell = nn.Linear(d, 25)
        self.pres = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))

    def forward(self, X):
        B = X.shape[0]
        tok = X.permute(0, 2, 1, 3).reshape(B, 15, 100)
        miss = (X[:, 3].sum(-1) == 0).float()[..., None]               # whole minute missing
        h = self.inp(tok) + self.pos + miss * self.miss
        h = self.norm(self.enc(h))
        return torch.sigmoid(self.cell(h)), self.pres(h.mean(1)).squeeze(-1)


class GridCNN(nn.Module):
    def __init__(self, c=96, blocks=6):
        super().__init__()
        self.stem = nn.Conv2d(4, c, 3, padding=1)
        self.blocks = nn.ModuleList([nn.Sequential(nn.BatchNorm2d(c), nn.GELU(), nn.Conv2d(c, c, 3, padding=1))
                                     for _ in range(blocks)])
        self.ctx = nn.Sequential(nn.Linear(c, c), nn.GELU(), nn.Linear(c, c))
        self.out = nn.Conv2d(c, 1, 1)
        self.pres = nn.Sequential(nn.Linear(c, c), nn.GELU(), nn.Linear(c, 1))

    def forward(self, X):
        h = self.stem(X)
        for i, b in enumerate(self.blocks):
            h = h + b(h)
            if i == len(self.blocks) // 2 - 1:
                h = h + self.ctx(h.mean((2, 3)))[:, :, None, None]     # window-level context
        return torch.sigmoid(self.out(h)).squeeze(1), self.pres(h.mean((2, 3))).squeeze(-1)


class TempCNN(nn.Module):
    """Small local CNN over minutes (user fact: previous attempt's CNN had 64 channels, 2 layers, per-cell head).
    Each minute's 4 x 25 feature vector is the channel input; receptive field (2k-1) minutes; no window-wide branch."""
    def __init__(self, c=64, k=3):
        super().__init__()
        self.c1 = nn.Conv1d(100, c, k, padding=k // 2); self.c2 = nn.Conv1d(c, c, k, padding=k // 2)
        self.cell = nn.Conv1d(c, 25, 1); self.pres = nn.Linear(c, 1)

    def forward(self, X):
        B = X.shape[0]
        h = X.permute(0, 1, 3, 2).reshape(B, 100, 15)                  # (B, 4*25, 15 minutes)
        h = F.gelu(self.c2(F.gelu(self.c1(h))))
        return torch.sigmoid(self.cell(h)).transpose(1, 2), self.pres(h.mean(2)).squeeze(-1)


class SmallGridCNN(nn.Module):
    """2-layer 2-D CNN over the 15 x 25 grid, 64 channels, per-cell 1x1 head, no batch norm, no window-wide branch."""
    def __init__(self, c=64):
        super().__init__()
        self.c1 = nn.Conv2d(4, c, 3, padding=1); self.c2 = nn.Conv2d(c, c, 3, padding=1)
        self.cell = nn.Conv2d(c, 1, 1); self.pres = nn.Linear(c, 1)

    def forward(self, X):
        h = F.gelu(self.c2(F.gelu(self.c1(X))))
        return torch.sigmoid(self.cell(h)).squeeze(1), self.pres(h.mean((2, 3))).squeeze(-1)


def features6(dB):
    with torch.autocast(device_type=dB.device.type, enabled=False):
        return _features6(dB.float())


def _features6(dB):
    """Inputs as described for the previous attempt's model (user fact 2026-11-23): cell level vs the window's broadband
    level; each band's deviation from its own window median; excess over the window's 10th percentile in dB and as an
    energy fraction. Guesses (not in the fact): 'broadband level' = 10 log10 of the mean cell energy; the 10th percentile is
    one value per window over observed cells; excess is clipped at 0; channels 5-6 = dB minus window median, and the mask."""
    M = torch.isfinite(dB); Mf = M.float(); B = dB.shape[0]; z = torch.zeros((), device=dB.device)
    flat = torch.where(M, dB, torch.full((), float('nan'), device=dB.device)).reshape(B, -1)
    med = torch.nanmedian(flat, dim=1).values[:, None, None]
    d = torch.where(M, dB - med, z)
    E = torch.where(M, 10 ** (d / 10), z)
    bb = 10 * torch.log10((E.sum((1, 2)) / Mf.sum((1, 2)).clamp(min=1)).clamp(min=1e-30))[:, None, None]
    c1 = torch.where(M, (d - bb) / 10, z)
    bmed = torch.nanmedian(torch.where(M, dB, torch.full((), float('nan'), device=dB.device)), dim=1, keepdim=True).values
    c2 = torch.nan_to_num(torch.where(M, (dB - bmed) / 10, z))
    p10 = torch.nanquantile(flat, 0.10, dim=1)[:, None, None]
    ex = torch.where(M, (dB - p10).clamp(min=0), z)
    c3 = ex / 10
    c4 = torch.where(M, 1 - 10 ** (-ex / 10), z)
    c5 = d / 10
    X = torch.stack([c1, c2, c3, c4, c5, Mf], 1)                         # (B,6,15,25)
    return X, E, M


class OldHybrid(nn.Module):
    """Previous attempt's model as described (user fact): 3x5 conv stem (64 ch) over 6 inputs per cell -> each minute's
    features projected to a 256-wide token -> 2-layer Transformer across the 15 minutes -> projected back and added to the
    cell features, plus a window-wide context vector -> 1x1 per-cell output (added fraction) and a presence output.
    Guesses: 3 minutes x 5 bands kernel; back-projection per cell (256 -> 64 x 25); GELU before the output."""
    six = True

    def __init__(self, c=64, d=256, layers=2, heads=8, ff=1024):
        super().__init__()
        self.c = c
        self.stem = nn.Conv2d(6, c, (3, 5), padding=(1, 2))
        self.tok = nn.Linear(c * 25, d); self.pos = nn.Parameter(torch.zeros(1, 15, d))
        enc = nn.TransformerEncoderLayer(d, heads, ff, dropout=0.0, batch_first=True, norm_first=True, activation='gelu')
        self.enc = nn.TransformerEncoder(enc, layers); self.norm = nn.LayerNorm(d)
        self.back = nn.Linear(d, c * 25); self.ctx = nn.Linear(d, c)
        self.out = nn.Conv2d(c, 1, 1); self.pres = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))

    def forward(self, X):
        B = X.shape[0]
        h = F.gelu(self.stem(X))                                          # (B,c,15,25)
        t = self.tok(h.permute(0, 2, 1, 3).reshape(B, 15, -1)) + self.pos
        t = self.norm(self.enc(t))                                        # (B,15,d)
        back = self.back(t).reshape(B, 15, self.c, 25).permute(0, 2, 1, 3)
        g = t.mean(1)
        h = F.gelu(h + back + self.ctx(g)[:, :, None, None])
        return torch.sigmoid(self.out(h)).squeeze(1), self.pres(g).squeeze(-1)


def features_old(dB):
    with torch.autocast(device_type=dB.device.type, enabled=False):
        return _features_old(dB.float())


def _features_old(dB):
    """Inputs of the .9597 file's models (user fact read from its code, 2026-11-23), layout (B,6,15,25):
    (1) cell dB minus its band's window median /10; (2) band's window-mean energy relative to the window total, dB /10;
    (3) cell dB minus the window broadband level /10; (4) observed mask; (5) (broadband - 80)/20; (6) observed minutes/15.
    Broadband = 10 log10(sum over bands of each band's mean energy over observed minutes)."""
    M = torch.isfinite(dB); Mf = M.float(); B = dB.shape[0]; z = torch.zeros((), device=dB.device)
    nan = torch.full((), float('nan'), device=dB.device)
    ref = torch.nanmedian(torch.where(M, dB, nan).reshape(B, -1), dim=1).values[:, None, None]   # numerical reference only
    d = torch.where(M, dB - ref, z)
    E = torch.where(M, 10 ** (d / 10), z)                                    # relative cell energy
    bmed = torch.nanmedian(torch.where(M, dB, nan), dim=1, keepdim=True).values
    c1 = torch.nan_to_num(torch.where(M, (dB - bmed) / 10, z))
    nb = Mf.sum(1, keepdim=True)                                             # observed minutes per band
    Eb = E.sum(1, keepdim=True) / nb.clamp(min=1)                            # band mean energy (B,1,25)
    tot = Eb.sum(2, keepdim=True).clamp(min=1e-30)                           # (B,1,1)
    c2 = torch.where(nb > 0, 10 * torch.log10(Eb.clamp(min=1e-30) / tot) / 10, z).expand(B, 15, 25)
    bb_rel = 10 * torch.log10(tot)                                           # broadband level relative to ref
    c3 = torch.where(M, (d - bb_rel) / 10, z)
    bb_abs = (bb_rel + ref)
    c5 = ((bb_abs - 80) / 20).expand(B, 15, 25)
    obs_min = (Mf.sum(2) > 0).float().sum(1)[:, None, None]
    c6 = (obs_min / 15).expand(B, 15, 25)
    X = torch.stack([c1, c2 * Mf.new_ones(1), c3, Mf, c5, c6], 1).contiguous()
    return X, E, M


class _ResBlock(nn.Module):
    def __init__(self, c, dil):
        super().__init__()
        self.a = nn.Conv2d(c, c, (3, 5), padding=(1, 2 * dil), dilation=(1, dil))
        self.b = nn.Conv2d(c, c, 3, padding=1); self.n = nn.GroupNorm(8, c)

    def forward(self, h):
        return h + F.gelu(self.n(self.b(self.a(h))))


class OldModel(nn.Module):
    """The .9597 file's model (user fact read from its code): 3x5 stem (64) -> GELU -> 4 residual blocks [3x5 conv, band
    dilation 1,2,4,1, then 3x3 conv, GroupNorm(8), GELU] -> minute tokens (256) + learned position -> 2-layer pre-norm
    Transformer (8 heads, ff 1024, dropout .1, unobserved minutes masked) -> projected back and added -> window context
    (mean over observed minutes -> 256 -> 64) added to every cell -> 1x1 conv per-cell logit. Presence head on pooled tokens
    + context (loss only). Guess: GELU between the two context layers."""
    old = True

    def __init__(self, c=64, d=256):
        super().__init__()
        self.c = c
        self.stem = nn.Conv2d(6, c, (3, 5), padding=(1, 2))
        self.blocks = nn.ModuleList([_ResBlock(c, k) for k in (1, 2, 4, 1)])
        self.tok = nn.Linear(c * 25, d); self.pos = nn.Parameter(torch.zeros(1, 15, d))
        enc = nn.TransformerEncoderLayer(d, 8, 1024, dropout=0.1, batch_first=True, norm_first=True, activation='gelu')
        self.enc = nn.TransformerEncoder(enc, 2, enable_nested_tensor=False)
        self.back = nn.Linear(d, c * 25)
        self.ctx = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, c))
        self.out = nn.Conv2d(c, 1, 1)
        self.pres = nn.Linear(d + c, 1)

    def forward(self, X):
        B = X.shape[0]
        h = F.gelu(self.stem(X))
        for b in self.blocks: h = b(h)
        obs = X[:, 3].sum(2) > 0                                              # (B,15) observed minutes
        t = self.tok(h.permute(0, 2, 1, 3).reshape(B, 15, -1)) + self.pos
        t = self.enc(t, src_key_padding_mask=~obs)
        t = torch.nan_to_num(t)
        h = h + self.back(t).reshape(B, 15, self.c, 25).permute(0, 2, 1, 3)
        w = obs.float()[..., None]
        pooled = (t * w).sum(1) / w.sum(1).clamp(min=1)
        cx = self.ctx(pooled)
        h = h + cx[:, :, None, None]
        return torch.sigmoid(self.out(h)).squeeze(1), self.pres(torch.cat([pooled, cx], 1)).squeeze(-1)


def feats_for(model):
    if getattr(model, 'old', False): return features_old
    return features6 if getattr(model, 'six', False) else features


def build(name):
    return {'transformer': MinuteTransformer, 'cnn': GridCNN, 'tcn3': lambda: TempCNN(k=3), 'tcn5': lambda: TempCNN(k=5),
            'cnn2': SmallGridCNN, 'old': OldHybrid, 'old2': OldModel}[name]()


def share_of(f, E):
    return (f * E).sum((1, 2)) / E.sum((1, 2)).clamp(min=1e-30)


def predict(model, dB, tta=True):
    features = feats_for(model)
    X, E, M = features(dB)
    f, p = model(X)
    s = share_of(f.float(), E)
    if tta:
        X2, E2, _ = features(dB.flip(1))
        f2, p2 = model(X2)
        s = 0.5 * (s + share_of(f2.float(), E2)); p = 0.5 * (p.float() + p2.float())
    return s, torch.sigmoid(p)
