"""On-the-fly window generator (DESIGN.md §5 and §11). All mixing in linear energy, on the GPU.

A window = SA background (15 clock minutes, real gaps) + up to 3 passages (counted) + up to 1 ambient (uncounted).
Each component: [segment crop] -> reversal -> stretch -> whole-minute placement -> envelope -> smooth channel -> energy.
Label (S14): sum over observed cells of passage energy / sum of mixture energy, computed before 0.1-dB rounding.
"""
import numpy as np, torch

RECIPES = {
    # Recipe A (bold): 509 passages counted (typed + type-0), 16 ambient uncounted, ambient covers the window,
    # withheld-time station weights, >= 5 observed minutes.
    'A': dict(pass_kinds=(0, 1), amb_kinds=(2,), amb_mode='full', station_w='A', min_obs=5),
    # Recipe B (obvious): 487 typed passages counted, all 38 'background' uncounted, ambient passage-length pieces,
    # released-minute station weights, >= 10 observed minutes.
    'B': dict(pass_kinds=(0,), amb_kinds=(1, 2), amb_mode='passage_len', station_w='B', min_obs=10),
    # Robust variants (RESULTS.md: recipe A taught a coverage shortcut). Coverage is randomised for ambient (whole window /
    # passage-length piece / step starting or ending mid-window) and passages (20% hang over a window edge), so only a
    # recording's identity separates counted from uncounted. A2 and B2 differ only in the label of the 22 type-0 clips.
    # Spectral shape of every clip kept intact apart from a smooth tilt/curvature: no LF roll-off (FACTS: spectral
    # slides cost .018; wider smooth tilt had no readable effect).
    'A2': dict(pass_kinds=(0, 1), amb_kinds=(2,), amb_mode='mixed', station_w='A', min_obs=5, p_edge_pass=0.2, p_lf=0.0),
    'B2': dict(pass_kinds=(0,), amb_kinds=(1, 2), amb_mode='mixed', station_w='A', min_obs=5, p_edge_pass=0.2, p_lf=0.0),
    # + scattered-blank robustness (RESULTS.md: A2 seed 1 lost 0.025 with scattered blank cells, 0.053 with a missing band)
    'A2d': dict(pass_kinds=(0, 1), amb_kinds=(2,), amb_mode='mixed', station_w='A', min_obs=5, p_edge_pass=0.2, p_lf=0.0,
                p_cell_drop=0.10, p_band_drop=0.03),
    'B2d': dict(pass_kinds=(0,), amb_kinds=(1, 2), amb_mode='mixed', station_w='A', min_obs=5, p_edge_pass=0.2, p_lf=0.0,
                p_cell_drop=0.10, p_band_drop=0.03),
    # + minute-alignment robustness: each drawn clip uses a conversion with minute boundaries shifted by k x 2 s
    # (k uniform 1..29 with prob p_offset, else the standard k = 0). RESULTS.md 2026-11-22 board pair.
    'B2o': dict(pass_kinds=(0,), amb_kinds=(1, 2), amb_mode='mixed', station_w='A', min_obs=5, p_edge_pass=0.2, p_lf=0.0,
                p_cell_drop=0.10, p_band_drop=0.03, p_offset=0.8),
    # unseen-decoy diagnostic: 6 uncounted clips (3 ambient + 3 type-0, seed 2611) never seen in training
    'B2h': dict(pass_kinds=(0,), amb_kinds=(1, 2), amb_mode='mixed', station_w='A', min_obs=5, p_edge_pass=0.2, p_lf=0.0,
                p_cell_drop=0.10, p_band_drop=0.03, amb_hold=(189, 338, 451, 510, 511, 520), amb_hold_mode='exclude'),
    # multiple uncounted pieces per window (1/2/3 = 50/30/20%); one change from B2d (2026-11-23 AMB sweep)
    'B2m': dict(pass_kinds=(0,), amb_kinds=(1, 2), amb_mode='mixed', station_w='A', min_obs=5, p_edge_pass=0.2, p_lf=0.0,
                p_cell_drop=0.10, p_band_drop=0.03, amb_count_p=(0.5, 0.3, 0.2)),
    # B2m with up to 5 uncounted pieces (1..5 = 30/25/20/15/10%, mean 2.5 vs B2m's 1.7); one change from B2m (H-lib, 7 Dec)
    'B2m5': dict(pass_kinds=(0,), amb_kinds=(1, 2), amb_mode='mixed', station_w='A', min_obs=5, p_edge_pass=0.2, p_lf=0.0,
                p_cell_drop=0.10, p_band_drop=0.03, amb_count_p=(0.3, 0.25, 0.2, 0.15, 0.1)),
    # B2m with uncounted sound in 80% of windows (COMMON 0.40); one change from B2m. B2h's -0.108 from 6/38 hidden clips
    # implies most test rows carry library uncounted sound (H-lib, 7 Dec)
    'B2ma': dict(pass_kinds=(0,), amb_kinds=(1, 2), amb_mode='mixed', station_w='A', min_obs=5, p_edge_pass=0.2, p_lf=0.0,
                p_cell_drop=0.10, p_band_drop=0.03, amb_count_p=(0.5, 0.3, 0.2), p_ambient=0.8),
    # B2ma pushed to uncounted sound in every window (p_ambient 1.0); one change from B2ma (G3 read +0.0017 vs G1, 7 Dec)
    'B2mA': dict(pass_kinds=(0,), amb_kinds=(1, 2), amb_mode='mixed', station_w='A', min_obs=5, p_edge_pass=0.2, p_lf=0.0,
                p_cell_drop=0.10, p_band_drop=0.03, amb_count_p=(0.5, 0.3, 0.2), p_ambient=1.0),
    # B2ma + virtual stations on half the backgrounds (user fact 7: flat on public, -10% error on an unheard station / withheld periods)
    'B2mav': dict(pass_kinds=(0,), amb_kinds=(1, 2), amb_mode='mixed', station_w='A', min_obs=5, p_edge_pass=0.2, p_lf=0.0,
                p_cell_drop=0.10, p_band_drop=0.03, amb_count_p=(0.5, 0.3, 0.2), p_ambient=0.8, p_vstation=0.5),
    # B2mav + wider vessel level range (rho -25..15 dB vs COMMON -20..10): one change; last untested knob of the addition step
    'B2mavW': dict(pass_kinds=(0,), amb_kinds=(1, 2), amb_mode='mixed', station_w='A', min_obs=5, p_edge_pass=0.2, p_lf=0.0,
                p_cell_drop=0.10, p_band_drop=0.03, amb_count_p=(0.5, 0.3, 0.2), p_ambient=0.8, p_vstation=0.5, rho=(-25.0, 15.0)),
    # B2mav + minute-alignment offsets (p_offset 0.8): one change; board liked offsets (B2o 0.9426 vs B2 0.9399, 3 seeds)
    'B2mavo': dict(pass_kinds=(0,), amb_kinds=(1, 2), amb_mode='mixed', station_w='A', min_obs=5, p_edge_pass=0.2, p_lf=0.0,
                p_cell_drop=0.10, p_band_drop=0.03, amb_count_p=(0.5, 0.3, 0.2), p_ambient=0.8, p_vstation=0.5, p_offset=0.8),
    # B2mav + wider time trajectories: time-stretch on half the clips (COMMON 0.1) over 0.5-2.0x (COMMON 0.67-1.5x); one change
    'B2mavt': dict(pass_kinds=(0,), amb_kinds=(1, 2), amb_mode='mixed', station_w='A', min_obs=5, p_edge_pass=0.2, p_lf=0.0,
                p_cell_drop=0.10, p_band_drop=0.03, amb_count_p=(0.5, 0.3, 0.2), p_ambient=0.8, p_vstation=0.5,
                p_stretch=0.5, stretch=(0.5, 2.0)),
    # B2mav + imposed approach/closest-point/departure envelope on passages (env_mode 'cpa', 10-25 dB swings): one change
    'B2mavc': dict(pass_kinds=(0,), amb_kinds=(1, 2), amb_mode='mixed', station_w='A', min_obs=5, p_edge_pass=0.2, p_lf=0.0,
                p_cell_drop=0.10, p_band_drop=0.03, amb_count_p=(0.5, 0.3, 0.2), p_ambient=0.8, p_vstation=0.5, env_mode='cpa'),
    # B2m + minute-alignment offsets (B2o's p_offset 0.8); FACTS: the old best's largest bundle included 2-s re-timing
    'B2mo': dict(pass_kinds=(0,), amb_kinds=(1, 2), amb_mode='mixed', station_w='A', min_obs=5, p_edge_pass=0.2, p_lf=0.0,
                p_cell_drop=0.10, p_band_drop=0.03, amb_count_p=(0.5, 0.3, 0.2), p_offset=0.8),
    # Replica of the previous attempt's .9597 settings for counts / uncounted sound (user facts, 2026-11-23): 30% windows
    # without a vessel, a second vessel in 5% of windows, ONE uncounted piece in 50% of windows (independent), pool = 16
    # ambient (9 parts) + all 38 (1 part), excerpt 1-30 min, level -25..+15 dB log-odds of share. Everything else as B2d.
    'B2r': dict(pass_kinds=(0,), amb_kinds=(1, 2), amb_mode='full', station_w='A', min_obs=5, p_edge_pass=0.2, p_lf=0.0,
                p_cell_drop=0.10, p_band_drop=0.03, p_passage=0.70, count_p=(1 - 0.05 / 0.70, 0.05 / 0.70, 0.0),
                p_ambient=0.5, amb_count=1, amb_rho=(-25.0, 15.0), amb_rho_mode='db', amb_pool_w=0.9, amb_excerpt=(1, 30)),
    # B2 + LF roll-off on half of all rendered clips (corner 40-150 Hz, 6-12 dB/oct); one change (2026-11-23 evening)
    'B2lf': dict(pass_kinds=(0,), amb_kinds=(1, 2), amb_mode='mixed', station_w='A', min_obs=5, p_edge_pass=0.2, p_lf=0.5,
                p_cell_drop=0.10, p_band_drop=0.03),
    # Generator probes on the B2r recipe (2026-11-23 evening). G-bg: equal weight per SA site and no synthetic blanks.
    # G-en: reference energy drawn as a uniform share (0.01-0.95) instead of uniform log-odds (-20..+10 dB).
    'B2rbg': dict(pass_kinds=(0,), amb_kinds=(1, 2), amb_mode='full', station_w='U', min_obs=5, p_edge_pass=0.2, p_lf=0.0,
                p_cell_drop=0.0, p_band_drop=0.0, p_passage=0.70, count_p=(1 - 0.05 / 0.70, 0.05 / 0.70, 0.0),
                p_ambient=0.5, amb_count=1, amb_rho=(-25.0, 15.0), amb_rho_mode='db', amb_pool_w=0.9, amb_excerpt=(1, 30)),
    'B2ren': dict(pass_kinds=(0,), amb_kinds=(1, 2), amb_mode='full', station_w='A', min_obs=5, p_edge_pass=0.2, p_lf=0.0,
                p_cell_drop=0.10, p_band_drop=0.03, p_passage=0.70, count_p=(1 - 0.05 / 0.70, 0.05 / 0.70, 0.0),
                p_ambient=0.5, amb_count=1, amb_rho=(-25.0, 15.0), amb_rho_mode='db', amb_pool_w=0.9, amb_excerpt=(1, 30),
                rho_mode='share_u'),
    # Leave-one-site-out (St Francis, index 6) on the B2 recipe: how much worse is an unseen site? (2026-11-23 evening)
    'B2xs': dict(pass_kinds=(0,), amb_kinds=(1, 2), amb_mode='mixed', station_w='A', min_obs=5, p_edge_pass=0.2, p_lf=0.0,
                p_cell_drop=0.10, p_band_drop=0.03, station_exclude=(6,)),
    'B2hw': dict(pass_kinds=(0,), amb_kinds=(1, 2), amb_mode='full', station_w='A', min_obs=5, p_edge_pass=0.2, p_lf=0.0,
                p_cell_drop=0.10, p_band_drop=0.03, amb_hold=(189, 338, 451, 510, 511, 520), amb_hold_mode='exclude'),
}
COMMON = dict(p_passage=0.75, count_p=(0.80, 0.16, 0.04), p_ambient=0.40, rho=(-20.0, 10.0),
              p_rev=0.5, p_stretch=0.1, stretch=(0.67, 1.5), p_env=0.7, env_ramp=4.0, p_bump=0.5, bump=4.0,
              tilt=8.0, curv=4.0, p_lf=0.3, lf_corner=(40.0, 150.0), lf_slope=(6.0, 12.0),
              p_12k_blank=0.5, round_db=True, p_win_rev=0.5, p_edge_pass=0.0,
              rho_mode='db', env_mode='mild', amb_excl=False,   # sensitivity switches (defaults = DESIGN picks)
              p_cell_drop=0.0, cell_drop_frac=(0.01, 0.05), p_band_drop=0.0,   # scattered-blank robustness
              p_offset=0.0, offset_lib='work/data/lib_offsets.npz',
              amb_hold=(), amb_hold_mode='none',
              amb_count=1, amb_len_fixed=0, amb_rho=None, amb_rho_mode=None,
              amb_count_p=None, amb_pool_w=None, amb_excerpt=None, station_exclude=(),
              p_vstation=0.0, vs_lvl=10.0, vs_tilt=8.0, vs_curv=4.0)   # per-window number of uncounted pieces (1..k) with these probabilities   # uncounted-sound sensitivity worlds   # held-out uncounted clips: 'exclude' (train) / 'only' (val)   # minute-boundary offset (k x 2 s) per draw
CENTRES = 10.0 ** (1.5 + 0.1 * np.arange(25))


class Generator:
    def __init__(self, prep_path, recipe, split, device, seed=0, overrides=None):
        cfg = dict(COMMON); cfg.update(RECIPES[recipe]); cfg.update(overrides or {}); self.cfg = cfg
        z = np.load(prep_path)
        dev = self.dev = torch.device(device)
        self.g = torch.Generator(device=dev); self.g.manual_seed(seed)
        self.rows = torch.tensor(z['rows'], device=dev)                      # (N,25) dB
        self.map = torch.tensor(z['map'], device=dev)                        # clock -> row, -1 gap
        k = cfg['min_obs']
        starts = z[f'starts_{split}_{k}']; srec = z[f'startrec_{split}_{k}']
        rec_station = z['rec_station']; self.rec_is12k = torch.tensor(z['rec_is12k'], device=dev)
        st_of_start = rec_station[srec]
        w = np.ones(len(z['w_station_A'])) if cfg['station_w'] == 'U' else z['w_station_' + cfg['station_w']].astype(float)
        present = np.bincount(st_of_start, minlength=len(w)) > 0
        for k_ex in cfg['station_exclude']: w[k_ex] = 0.0          # leave-site-out: never draw backgrounds from these sites
        w = np.where(present, w, 0); w = w / w.sum()
        # per-start sampling weight: station weight spread uniformly over that station's starts
        cnt = np.bincount(st_of_start, minlength=len(w))
        pw = w[st_of_start] / cnt[st_of_start]
        self.starts = torch.tensor(starts, device=dev)
        self.start_rec = torch.tensor(srec, device=dev).long()
        self.start_station = torch.tensor(st_of_start, device=dev).long()
        self.start_p = torch.tensor(pw / pw.sum(), device=dev, dtype=torch.float32)
        self.station_w = w
        # library
        lib = torch.tensor(z['lib'], device=dev); L = torch.tensor(z['lib_len'], device=dev).long()
        kind = z['lib_kind']
        if cfg.get('lib_override'):                 # robustness worlds: same clips, alternative conversion
            zz = np.load(cfg['lib_override'])
            lib = torch.tensor(zz['lib'], device=dev); L = torch.tensor(zz['lib_len'], device=dev).long()
        self.lib, self.lib_len = lib, L
        self.n_off = 1
        if cfg['p_offset'] > 0:                     # flatten (clip, offset) -> clip * 30 + k
            zo = np.load(cfg['offset_lib']); self.n_off = zo['lib'].shape[1]
            self.lib = torch.tensor(zo['lib'].reshape(-1, *zo['lib'].shape[2:]), device=dev)
            self.lib_len = torch.tensor(zo['lib_len'].reshape(-1), device=dev).long()
        self.pass_idx = torch.tensor(np.nonzero(np.isin(kind, cfg['pass_kinds']))[0], device=dev)
        amb = np.nonzero(np.isin(kind, cfg['amb_kinds']))[0]
        if cfg['amb_hold_mode'] == 'exclude': amb = np.setdiff1d(amb, cfg['amb_hold'])
        elif cfg['amb_hold_mode'] == 'only': amb = np.intersect1d(amb, cfg['amb_hold'])
        assert len(amb) > 0
        self.amb_idx = torch.tensor(amb, device=dev)
        self.amb_p = None
        if cfg['amb_pool_w'] is not None:           # w from kind-2 (ambient) clips, 1-w uniform over the whole uncounted pool
            k2 = np.isin(kind[amb], (2,)); pw_ = (1 - cfg['amb_pool_w']) / len(amb) + cfg['amb_pool_w'] * k2 / k2.sum()
            self.amb_p = torch.tensor(pw_ / pw_.sum(), device=dev, dtype=torch.float32)
        self.pass_len = L[self.pass_idx]
        u = torch.linspace(-1, 1, 25, device=dev)
        self.u = u; self.f = torch.tensor(CENTRES, device=dev, dtype=torch.float32)

    def U(self, *shape, lo=0.0, hi=1.0):
        return lo + (hi - lo) * torch.rand(*shape, generator=self.g, device=self.dev)

    def background(self, B):
        i = torch.multinomial(self.start_p, B, replacement=True, generator=self.g)
        s = self.starts[i]
        idx = self.map[s[:, None] + torch.arange(15, device=self.dev)[None]]      # (B,15)
        obs = idx >= 0
        dB = torch.where(obs[..., None], self.rows[idx.clamp(min=0)], torch.full((), float('nan'), device=self.dev))
        M = obs[..., None].expand(-1, -1, 25).clone()
        rec = self.start_rec[i]
        blank = (self.rec_is12k[rec] == 1) & (self.U(B) < self.cfg['p_12k_blank'])
        M[blank, :, 23:] = False
        if self.cfg['p_cell_drop'] > 0:             # scattered blank cells (e.g. single bad values blanked by QC)
            on = self.U(B) < self.cfg['p_cell_drop']
            frac = self.U(B, lo=self.cfg['cell_drop_frac'][0], hi=self.cfg['cell_drop_frac'][1])
            M = M & ~(on[:, None, None] & (self.U(B, 15, 25) < frac[:, None, None]))
        if self.cfg['p_band_drop'] > 0:             # one whole band missing across the window
            on = self.U(B) < self.cfg['p_band_drop']
            band = torch.randint(25, (B,), generator=self.g, device=self.dev)
            M = M & ~(on[:, None, None] & (torch.arange(25, device=self.dev)[None, None] == band[:, None, None]))
        if self.cfg['p_vstation'] > 0:              # 'virtual stations': random smooth colour + level on the background (user fact 7)
            on = (self.U(B) < self.cfg['p_vstation']).float()
            lvl = self.U(B, lo=-self.cfg['vs_lvl'], hi=self.cfg['vs_lvl'])
            tl = self.U(B, lo=-self.cfg['vs_tilt'], hi=self.cfg['vs_tilt']); cv = self.U(B, lo=-self.cfg['vs_curv'], hi=self.cfg['vs_curv'])
            col = lvl[:, None] + 0.5 * tl[:, None] * self.u[None] + cv[:, None] * (self.u[None] ** 2 - 1 / 3)   # (B,25) dB
            dB = dB + on[:, None, None] * col[:, None, :]
        dB = torch.where(M, dB, torch.full((), float('nan'), device=self.dev))
        return dB, M, self.start_station[i]

    def render(self, clip, active, ambient):
        """clip: (B,) library indices; returns (B,15,25) linear energy (unit-free), zero where inactive."""
        cfg, B, dev = self.cfg, clip.shape[0], self.dev
        if self.n_off > 1:
            k = torch.randint(1, self.n_off, (B,), generator=self.g, device=dev)
            k = torch.where(self.U(B) < cfg['p_offset'], k, torch.zeros_like(k))
            clip = clip * self.n_off + k
        L = self.lib_len[clip].float()
        # segment length (crop before anything else)
        edge = torch.zeros(B, dtype=torch.bool, device=dev)
        if ambient and cfg['amb_mode'] in ('passage_len', 'mixed'):
            pl = self.pass_len[torch.randint(len(self.pass_len), (B,), generator=self.g, device=dev)].float()
            if cfg['amb_mode'] == 'passage_len':
                Ls = torch.minimum(L, pl)
            else:                                   # mixed: 0 whole window, 1 passage-length piece, 2 step
                mode = torch.randint(3, (B,), generator=self.g, device=dev)
                Ls = torch.where(mode == 1, torch.minimum(L, pl), L)
                edge = mode == 2
        else:
            Ls = L
            if not ambient and cfg['p_edge_pass'] > 0:
                edge = self.U(B) < cfg['p_edge_pass']
        if ambient and cfg['amb_len_fixed'] > 0:
            Ls = torch.minimum(L, torch.full_like(L, float(cfg['amb_len_fixed']))); edge = torch.zeros_like(edge)
        if ambient and cfg['amb_excerpt'] is not None:   # random excerpt length (minutes), uniform integer lo..hi
            d = torch.randint(cfg['amb_excerpt'][0], cfg['amb_excerpt'][1] + 1, (B,), generator=self.g, device=dev).float()
            Ls = torch.minimum(L, d); edge = torch.zeros_like(edge)
        off = torch.floor(self.U(B) * (L - Ls + 1)).clamp(max=L - Ls)
        rev = self.U(B) < cfg['p_rev']
        st = torch.where(self.U(B) < cfg['p_stretch'],
                         torch.exp(self.U(B, lo=np.log(cfg['stretch'][0]), hi=np.log(cfg['stretch'][1]))), torch.ones(B, device=dev))
        Lf = torch.clamp(torch.round(Ls * st), min=1)
        fits = Lf <= 15
        onset = torch.where(fits, torch.floor(self.U(B) * (15 - Lf + 1)).clamp(max=15 - Lf), torch.zeros(B, device=dev))
        crop = torch.where(fits, torch.zeros(B, device=dev), torch.floor(self.U(B) * (Lf - 15 + 1)).clamp(max=Lf - 15))
        onset_e = torch.floor(self.U(B) * (Lf + 14)).clamp(max=Lf + 13) - (Lf - 1)       # in [-(Lf-1), 14]
        onset = torch.where(edge, onset_e, onset); crop = torch.where(edge, torch.zeros_like(crop), crop)
        t = torch.arange(15, device=dev).float()[None]
        j = t - onset[:, None] + crop[:, None]                                    # index in stretched sequence
        valid = (j >= 0) & (j <= Lf[:, None] - 1)
        x = torch.where(Lf[:, None] > 1, j * (Ls[:, None] - 1) / (Lf[:, None] - 1).clamp(min=1), torch.zeros_like(j))
        x = torch.where(rev[:, None], Ls[:, None] - 1 - x, x).clamp(min=0)
        x = torch.minimum(x, Ls[:, None] - 1)
        src = off[:, None] + x
        lo = torch.floor(src).long(); hi = torch.clamp(lo + 1, max=(off + Ls - 1).long()[:, None]); w = (src - lo.float())[..., None]
        bi = torch.arange(B, device=dev)[:, None]
        C = (1 - w) * self.lib[clip[:, None], lo] + w * self.lib[clip[:, None], hi]   # (B,15,25)
        C = C * valid[..., None]
        # envelope (dB over minutes)
        env = torch.zeros(B, 15, device=dev)
        use = self.U(B) < cfg['p_env']
        ramp = self.U(B, lo=-cfg['env_ramp'], hi=cfg['env_ramp'])
        env = env + ramp[:, None] * (t - 7) / 14
        bump_on = self.U(B) < cfg['p_bump']
        amp = self.U(B, lo=-cfg['bump'], hi=cfg['bump']) * bump_on
        c0 = self.U(B, lo=0, hi=14); wd = self.U(B, lo=1, hi=5)
        env = env + amp[:, None] * torch.exp(-((t - c0[:, None]) / wd[:, None]) ** 2)
        env = env * use[:, None]
        if cfg['env_mode'] == 'cpa' and not ambient:
            # imposed approach-closest-point-departure: -10*alpha*log10(1 + ((t - tc)/tau)^2), 10-25 dB swings
            alpha = self.U(B, lo=1.0, hi=2.0); tc = self.U(B, lo=-2.0, hi=16.0)
            tau = torch.exp(self.U(B, lo=np.log(0.5), hi=np.log(4.0)))
            env = -10 * alpha[:, None] * torch.log10(1 + ((t - tc[:, None]) / tau[:, None]) ** 2)
        # channel (dB over bands)
        tilt = self.U(B, lo=-cfg['tilt'], hi=cfg['tilt']); curv = self.U(B, lo=-cfg['curv'], hi=cfg['curv'])
        ch = 0.5 * tilt[:, None] * self.u[None] + curv[:, None] * (self.u[None] ** 2 - 1 / 3)
        lf_on = self.U(B) < cfg['p_lf']
        fc = torch.exp(self.U(B, lo=np.log(cfg['lf_corner'][0]), hi=np.log(cfg['lf_corner'][1])))
        sl = self.U(B, lo=cfg['lf_slope'][0], hi=cfg['lf_slope'][1])
        att = sl[:, None] * torch.log2(fc[:, None] / self.f[None]).clamp(min=0)
        ch = ch - att * lf_on[:, None]
        C = C * 10 ** ((env[:, :, None] + ch[:, None, :]) / 10)
        return C * active[:, None, None]

    @torch.no_grad()
    def batch(self, B):
        cfg, dev = self.cfg, self.dev
        dB, M, station = self.background(B)
        ref = torch.nanmedian(dB.reshape(B, -1), dim=1).values                    # window reference level
        Ebg = torch.where(M, 10 ** ((dB - ref[:, None, None]) / 10), torch.zeros((), device=dev))
        Ebg_obs = Ebg.sum((1, 2))
        has_pass = self.U(B) < cfg['p_passage']
        cp = torch.tensor(cfg['count_p'], device=dev)
        n = (torch.multinomial(cp, B, replacement=True, generator=self.g) + 1) * has_pass
        P = torch.zeros(B, 15, 25, device=dev)
        for k in range(3):
            clip = self.pass_idx[torch.randint(len(self.pass_idx), (B,), generator=self.g, device=dev)]
            C = self.render(clip, (n > k).float(), ambient=False)
            P = P + self.scale(C, M, Ebg_obs, Ebg)
        has_amb = self.U(B) < cfg['p_ambient']
        if cfg['amb_excl']:
            has_amb = has_amb & ~has_pass
        A = torch.zeros_like(P)
        if cfg['amb_count_p'] is not None:          # 1..k uncounted pieces per window (AMB sweep: count drives over-count)
            na = torch.multinomial(torch.tensor(cfg['amb_count_p'], device=dev), B, replacement=True, generator=self.g) + 1
            reps = [(has_amb & (na > k)).float() for k in range(len(cfg['amb_count_p']))]
        else:
            reps = [has_amb.float()] * cfg['amb_count']
        for act in reps:
            if self.amb_p is None:
                clip = self.amb_idx[torch.randint(len(self.amb_idx), (B,), generator=self.g, device=dev)]
            else:
                clip = self.amb_idx[torch.multinomial(self.amb_p, B, replacement=True, generator=self.g)]
            A = A + self.scale(self.render(clip, act, ambient=True), M, Ebg_obs, Ebg,
                               rho=cfg['amb_rho'], mode=cfg['amb_rho_mode'])
        Emix = Ebg + P + A
        Mf = M.float()
        share = (P * Mf).sum((1, 2)) / (Emix * Mf).sum((1, 2))
        fcell = torch.where(M, P / Emix.clamp(min=1e-30), torch.zeros((), device=dev))
        present = (P * Mf).sum((1, 2)) > 0
        out_dB = 10 * torch.log10(Emix.clamp(min=1e-30)) + ref[:, None, None]
        if cfg['round_db']:
            out_dB = torch.round(out_dB * 10) / 10
        out_dB = torch.where(M, out_dB, torch.full((), float('nan'), device=dev))
        flip = self.U(B) < cfg['p_win_rev']
        out_dB = torch.where(flip[:, None, None], out_dB.flip(1), out_dB)
        fcell = torch.where(flip[:, None, None], fcell.flip(1), fcell)
        wtype = has_pass.long() * 2 + has_amb.long()   # 0 empty, 1 ambient-only, 2 passage, 3 passage+ambient
        return dict(dB=out_dB, share=share, fcell=fcell, present=present.float(), wtype=wtype, station=station)

    def scale(self, C, M, Ebg_obs, Ebg=None, rho=None, mode=None):
        B = C.shape[0]
        rho_rng = rho if rho is not None else self.cfg['rho']
        mode = mode or self.cfg['rho_mode']
        if mode == 'share_u':                       # share of the component vs background drawn uniform
            sh = self.U(B, lo=0.01, hi=0.95); rho = 10 * torch.log10(sh / (1 - sh))
        else:
            rho = self.U(B, lo=rho_rng[0], hi=rho_rng[1])
        cobs = (C * M.float()).sum((1, 2))
        ref = Ebg_obs
        if mode == 'local' and Ebg is not None:     # relative to the background in the minutes the component occupies
            occ = (C.sum(2, keepdim=True) > 0).float()
            ref = (Ebg * M.float() * occ).sum((1, 2))
        s = torch.where(cobs > 0, 10 ** (rho / 10) * ref / cobs.clamp(min=1e-30), torch.zeros((), device=self.dev))
        return C * s[:, None, None]
