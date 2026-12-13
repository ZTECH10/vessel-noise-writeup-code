"""Do our acoustic indicators follow AIS vessel traffic? Pre-registered in PREREG_GFW.md (H1-H3 confirmatory, E1-E5 exploratory).

Inputs: data/gfw_cache/hourly_cells.parquet (scripts/50_gfw_presence.py; Global Fishing Watch AIS vessel presence, CC BY-NC 4.0),
the released South African band levels (--data), results/real_windows_G3.parquet (8-model ensemble), results/heldout_blocks.json
(tuned energy-rule floor percentile).
Outputs: results/gfw_daily.csv, results/gfw_validation.json, results/gfw_clock_offset.json, results/gfw_band_spectrum.csv,
figures/fig_gfw.png. One recorder at a time, NT threads, < 1.5 GB.
Usage: python scripts/51_gfw_vs_acoustics.py --data $SA
"""
import argparse, json, os, sys
import numpy as np, pandas as pd
from scipy.stats import rankdata
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from wu.realwin import iter_recorders, blank_above_nyquist, proxy
from wu.sa_lib import B as BANDS

os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
ap = argparse.ArgumentParser(); ap.add_argument('--data', required=True)
ap.add_argument('--n_perm', type=int, default=1999); ap.add_argument('--n_boot', type=int, default=2000)
ap.add_argument('--n_boot_e1', type=int, default=500)
a = ap.parse_args()
MIN_DAY_MIN, MIN_DAYS, MIN_HOUR_MIN = 12 * 60, 10, 30
LAGS = np.arange(-12, 13)
I63, I125 = BANDS.index('63.1'), BANDS.index('125.9')
FLOOR_P = json.load(open('results/heldout_blocks.json'))['tuning']['best_floor_percentile']
ATTRIB = ('Copyright 2026, Global Fishing Watch, Inc., https://globalfishingwatch.org/our-apis/ (bibliography form, GFW API terms; '
          'year from the copyright notice on globalfishingwatch.org, read 2026-12-10). On graphics: "Powered by Global Fishing Watch."')
CREDIT = 'Vessel presence: Global Fishing Watch, CC BY-NC 4.0 (public-global-presence v5.0, 4Wings API; https://globalfishingwatch.org/our-apis/)'

# ------------------------------------------------------------------ presence: hourly vessels per region
S = pd.read_csv(os.path.join(a.data, 'stations.csv')); S['code'] = S.site.str.extract(r'^(\d+)').astype(int); S = S.set_index('code')
HC = pd.read_parquet('data/gfw_cache/hourly_cells.parquet')
HC['hnum'] = (HC.time.astype('datetime64[s]').astype(np.int64) // 3600).astype(np.int64)


def coords(code):
    r = S.loc[code]; out = {'bay': (r.latitude_candidate, r.longitude_candidate)}
    if pd.notna(r.latitude_alternative): out['alt'] = (r.latitude_alternative, r.longitude_alternative)
    return out


def hourly_presence(code, lat, lon):
    """Dict region -> Series(hour number -> vessels present); zeros are implicit (missing hour = 0 vessels).
    'mv' regions (post-hoc P-b): moving vessels = per cell max(0, vessels now - vessels in its 3 x 3 neighbourhood the hour before)."""
    h = HC[HC.station == code]
    dy = (h.lat - lat).to_numpy() * 110.574; dx = (h.lon - lon).to_numpy() * 111.320 * np.cos(np.radians(lat))
    d = np.hypot(dx, dy); v = h.vessels.to_numpy(float); hn = h.hnum.to_numpy()
    ci = np.round(h.lat.to_numpy() * 100).astype(np.int64) + 5000; cj = np.round(h.lon.to_numpy() * 100).astype(np.int64) + 5000
    key = lambda hh, ii, jj: (hh * 10000 + ii) * 10000 + jj
    prev = pd.Series(np.tile(v, 9), index=np.concatenate([key(hn + 1, ci + di, cj + dj) for di in (-1, 0, 1) for dj in (-1, 0, 1)]))
    prev = prev.groupby(level=0).sum()
    mv = np.clip(v - prev.reindex(key(hn, ci, cj)).fillna(0).to_numpy(), 0, None)
    m = {'box10': (np.abs(dx) <= 10) & (np.abs(dy) <= 10), 'box25': (np.abs(dx) <= 25) & (np.abs(dy) <= 25),
         'c5': d <= 5, 'c10': d <= 10, 'c25': d <= 25}
    out = {k: pd.Series(v[mk], index=hn[mk]).groupby(level=0).sum() for k, mk in m.items()}
    out['mvbox10'] = pd.Series(mv[m['box10']], index=hn[m['box10']]).groupby(level=0).sum()
    w = v / np.maximum(d, 1.0)
    out['dw25'] = pd.Series(w[d <= 25], index=hn[d <= 25]).groupby(level=0).sum()
    out['mvdw25'] = pd.Series((mv / np.maximum(d, 1.0))[d <= 25], index=hn[d <= 25]).groupby(level=0).sum()
    return out


def daily_presence(hp, hours):
    """Per UTC day: P1 peak vessels in any hour, P2 vessel-hours. hours = all hour numbers to evaluate (zeros filled)."""
    out = {}
    for k, s in hp.items():
        x = s.reindex(hours, fill_value=0.0); day = hours // 24
        g = pd.Series(x.to_numpy(), index=day).groupby(level=0)
        out[f'P1_{k}'] = g.max(); out[f'P2_{k}'] = g.sum()
    return pd.DataFrame(out)


# ------------------------------------------------------------------ acoustics per recorder
def day_loop(X, good, mnum, shift=0, full=True):
    """Per export-clock day (minus `shift` minutes): observed minutes and hours, A1 metrics, band medians; hourly band energy means."""
    g = np.nonzero(good)[0]; dn = (mnum[g] - shift) // 1440
    cuts = np.r_[0, np.nonzero(np.diff(dn))[0] + 1, len(g)]
    rows, hrs, hband = [], [], []
    for s0, e0 in zip(cuts[:-1], cuts[1:]):
        idx = g[s0:e0]; Xd = X[idx]
        Ld = 10 * np.log10((10 ** (Xd[:, I63].astype(np.float64) / 10) + 10 ** (Xd[:, I125].astype(np.float64) / 10)) / 2)
        hh = (mnum[idx] - shift) // 60; hc = np.r_[0, np.nonzero(np.diff(hh))[0] + 1]
        r = dict(dnum=int(dn[s0]), obs_min=int(e0 - s0), obs_hours=int(len(hc)), A1=float(np.median(Ld)))
        if full:
            r.update(A1_63=float(np.median(Xd[:, I63])), A1_125=float(np.median(Xd[:, I125])),
                     A1b=float(np.percentile(Ld, 50) - np.percentile(Ld, 10)))
            with np.errstate(all='ignore'):
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore'); bm = np.nanmedian(Xd, axis=0)
            r.update({f'b{b}': float(x) for b, x in zip(BANDS, bm)})
            n_h = np.diff(np.r_[hc, len(idx)]); keep = n_h >= MIN_HOUR_MIN
            if keep.any():
                sums = np.add.reduceat(10 ** (Xd.astype(np.float64) / 10), hc, axis=0)
                hrs.append(hh[hc][keep]); hband.append((sums / n_h[:, None])[keep])
        rows.append(r)
    out = pd.DataFrame(rows).set_index('dnum')
    if not full: return out, None
    H_ = pd.DataFrame(10 * np.log10(np.concatenate(hband)), index=np.concatenate(hrs), columns=BANDS) if hband else pd.DataFrame(columns=BANDS)
    return out, H_


def win_days(w, shift=0):
    d = (w.mn - shift) // 1440
    wd = w.groupby(d).agg(n_win=('det', 'size'), n_det=('det', 'sum'), win_obs_min=('n_obs', 'sum'), A3=('rule', 'mean'))
    wd['A2'] = wd.n_det / (wd.win_obs_min / 60); wd.index.name = 'dnum'
    return wd


D = pd.read_parquet('results/real_windows_G3.parquet')
rows_daily, rows_shift, hourly_store, e3_store = [], [], {}, []
for gr in iter_recorders(a.data):
    code = int(gr['station'][:2]); rk = gr['station'] + '|' + gr['recorder']
    X = blank_above_nyquist(gr['X'], gr['recorder']); good = np.isfinite(X[:, 0]) & ~gr['bad']
    t0 = gr['t0']; m0 = int(t0.value // 60_000_000_000)                      # minute number of the first minute
    mnum = m0 + np.arange(len(X), dtype=np.int64)
    agg, hband = day_loop(X, good, mnum)
    if len(hband):
        hourly_store[rk] = dict(code=code, band_db=hband, L=10 * np.log10((10 ** (hband['63.1'] / 10) + 10 ** (hband['125.9'] / 10)) / 2))
    # ---- windows: detections, energy rule, model-free rise
    w = D[(D.station == gr['station']) & (D.recorder == gr['recorder'])].copy()
    off = ((w.t_start - t0) / pd.Timedelta(minutes=1)).round().astype(int).to_numpy()
    assert (off >= 0).all() and np.isfinite(X[off, 0]).all(), rk
    es, rise = np.empty(len(off)), np.empty(len(off), bool)
    for i in range(0, len(off), 2000):
        W = np.stack([X[o:o + 15] for o in off[i:i + 2000]]).astype(np.float64)
        Ew = 10 ** (W / 10); ok = np.isfinite(Ew)
        q = np.nanpercentile(np.where(ok, Ew, np.nan), FLOOR_P, axis=1, keepdims=True)
        es[i:i + 2000] = np.where(ok, np.clip(Ew - q, 0, None), 0).sum((1, 2)) / np.maximum(np.where(ok, Ew, 0).sum((1, 2)), 1e-30)
        rise[i:i + 2000] = proxy(W.astype(np.float32))
    w['rule'] = es; w['rise'] = rise; w['det'] = w.evidence > .5
    w['mn'] = m0 + off; w['h'] = w.mn // 60
    agg = agg.join(win_days(w))
    agg['q12min'] = agg.obs_min >= MIN_DAY_MIN; agg['q12h'] = agg.obs_hours >= 12
    agg = agg[agg.q12min | agg.q12h].copy()
    for c in ['A1', 'A1_63', 'A1_125'] + [f'b{b}' for b in BANDS]: agg[c] -= agg[c].median()   # recorder-relative (calibration cancels)
    agg['station'] = gr['station']; agg['recorder'] = gr['recorder']; agg['code'] = code
    rows_daily.append(agg.reset_index())
    sh, _ = day_loop(X, good, mnum, shift=120, full=False)                    # post-hoc P-d: export time - 2 h
    sh = sh.join(win_days(w, 120)); sh = sh[sh.obs_min >= MIN_DAY_MIN].copy()
    sh['station'] = gr['station']; sh['recorder'] = gr['recorder']; sh['code'] = code; rows_shift.append(sh.reset_index())
    e3_store.append(w.groupby('h').agg(det=('det', 'any'), rise=('rise', 'any')).assign(rk=rk, code=code).reset_index())
    print(f'{rk[:60]:60s} days>=12h {int(agg.q12min.sum()):4d} (>=12 clock hours {int(agg.q12h.sum()):4d})  windows {len(w):6d}  '
          f'detections {int(w.det.sum()):4d}', flush=True)
    del X, w, good, mnum


def attach_presence(DD, lags=True):
    parts = []
    for code, g in DD.groupby('code'):
        g = g.copy(); dp = pres[(code, 'bay')][1]
        for c in PCOLS:
            g[c] = g.dnum.map(dp[c])
            if lags: g[c + '_lagm1'] = (g.dnum - 1).map(dp[c]); g[c + '_lagp1'] = (g.dnum + 1).map(dp[c])
        if lags and (code, 'alt') in pres:
            da = pres[(code, 'alt')][1]
            for c in PCOLS: g[c + '_alt'] = g.dnum.map(da[c])
        parts.append(g)
    DD = pd.concat(parts, ignore_index=True)
    DD['rk'] = DD.station + '|' + DD.recorder
    DD['date'] = pd.to_datetime(DD.dnum * 86400, unit='s').dt.normalize()
    DD['ym'] = DD.date.dt.strftime('%Y-%m'); DD['wd'] = DD.date.dt.day_of_week
    assert DD[PCOLS].notna().all().all()
    return DD


ALL = pd.concat(rows_daily, ignore_index=True); SHIFT = pd.concat(rows_shift, ignore_index=True)
pres = {}                                                                       # presence per station coordinate, by UTC day
for code in sorted(ALL.code.unique()):
    for cname, (la, lo) in coords(code).items():
        hp = hourly_presence(code, la, lo)
        days = np.unique(np.concatenate([ALL.loc[ALL.code == code, 'dnum'], SHIFT.loc[SHIFT.code == code, 'dnum']]))
        dset = np.unique(np.concatenate([days - 1, days, days + 1]))
        hours = (dset[:, None] * 24 + np.arange(24)).ravel()
        pres[(code, cname)] = (hp, daily_presence(hp, hours))
PCOLS = list(pres[(1, 'bay')][1].columns)
ALL = attach_presence(ALL); SHIFT = attach_presence(SHIFT, lags=False)
DD = ALL[ALL.q12min].reset_index(drop=True)                                      # the pre-registered day rule


# ------------------------------------------------------------------ statistics
def _r(x, y):
    x = x - x.mean(); y = y - y.mean(); d = np.sqrt((x * x).sum() * (y * y).sum())
    return float((x * y).sum() / d) if d > 0 else np.nan


def per_recorder(df, pc, ac, resid=False):
    out = []
    for rk, g in df.groupby('rk', sort=True):
        g = g[[pc, ac, 'ym', 'wd']].dropna()
        rp, ra = rankdata(g[pc]), rankdata(g[ac])
        if resid:                                                               # remove year-month, then weekday means of ranks
            for col in ('ym', 'wd'):
                rp = rp - pd.Series(rp).groupby(g[col].to_numpy()).transform('mean').to_numpy()
                ra = ra - pd.Series(ra).groupby(g[col].to_numpy()).transform('mean').to_numpy()
        out.append(dict(rk=rk, station=rk.split('|')[0], n=len(g), rho=_r(rp, ra), rp=rp, ra=ra, ym=g.ym.to_numpy()))
    return out


def pooled(recs, rng_seed=0, perm=True, two_sided=False):
    use = [r for r in recs if r['n'] >= MIN_DAYS and np.isfinite(r['rho'])]
    if not use: return None
    n = np.array([r['n'] for r in use], float); rho = np.array([r['rho'] for r in use])
    est = float((n * rho).sum() / n.sum())
    st = np.array([r['station'] for r in use]); ust = np.unique(st); rng = np.random.default_rng(rng_seed)
    sn = np.array([n[st == s].sum() for s in ust]); snr = np.array([(n * rho)[st == s].sum() for s in ust])
    idx = rng.integers(0, len(ust), (a.n_boot, len(ust))); bs = snr[idx].sum(1) / sn[idx].sum(1)
    res = dict(rho=est, ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], recorders=len(use), stations=len(ust),
               days=int(n.sum()))
    if perm:
        rng = np.random.default_rng(rng_seed + 1); P = np.empty((a.n_perm, len(use)))
        for j, r in enumerate(use):
            strata = [np.nonzero(r['ym'] == m)[0] for m in np.unique(r['ym'])]
            rp = r['rp']; ra = r['ra'] - r['ra'].mean(); den = np.sqrt(((rp - rp.mean()) ** 2).sum() * (ra * ra).sum())
            Q = np.tile(rp, (a.n_perm, 1))
            for s in strata:
                if len(s) > 1: Q[:, s] = rp[s[np.argsort(rng.random((a.n_perm, len(s))), 1)]]
            P[:, j] = ((Q - rp.mean()) * ra).sum(1) / den if den > 0 else 0
            obs = r['rho']; pr = P[:, j]
            r['perm_p'] = float((1 + (np.abs(pr) >= abs(obs) - 1e-12).sum()) / (1 + a.n_perm)) if two_sided else float((1 + (pr >= obs - 1e-12).sum()) / (1 + a.n_perm))
        pool = (P * n).sum(1) / n.sum()
        res['perm_p'] = float((1 + (np.abs(pool) >= abs(est) - 1e-12).sum()) / (1 + a.n_perm)) if two_sided else float((1 + (pool >= est - 1e-12).sum()) / (1 + a.n_perm))
        res['perm_null_sd'] = float(pool.std())
    return res


def rec_table(recs, boot=True, seed=0):
    rng = np.random.default_rng(seed); out = []
    for r in recs:
        d = dict(recorder=r['rk'], n_days=r['n'], rho=None if not np.isfinite(r['rho']) else round(r['rho'], 4),
                 pooled=bool(r['n'] >= MIN_DAYS and np.isfinite(r['rho'])))
        if 'perm_p' in r: d['perm_p'] = r['perm_p']
        if boot and r['n'] >= MIN_DAYS and np.isfinite(r['rho']):
            bs = []
            for _ in range(1000):
                i = rng.integers(0, r['n'], r['n']); bs.append(_r(rankdata(r['rp'][i]), rankdata(r['ra'][i])))
            d['ci95_days'] = [round(float(np.nanpercentile(bs, 2.5)), 4), round(float(np.nanpercentile(bs, 97.5)), 4)]
        out.append(d)
    return out


def adjust(ps, method):
    ps = np.asarray(ps, float); m = len(ps); o = np.argsort(ps); adj = np.empty(m)
    if method == 'holm':
        v = np.maximum.accumulate((m - np.arange(m)) * ps[o]); adj[o] = np.minimum(v, 1)
    else:
        v = np.minimum.accumulate((ps[o] * m / (np.arange(m) + 1))[::-1])[::-1]; adj[o] = np.minimum(v, 1)
    return adj


def decide(h, res):
    r, (lo, hi) = res['rho'], res['ci95']
    if h == 'H1':
        return 'supported' if (r >= .15 and lo > 0) else 'contradicted' if (r <= 0 and hi < .15) else 'inconclusive'
    if h == 'H2':
        return 'supported' if (abs(r) <= .10 and lo >= -.15 and hi <= .15) else 'rejected (detections follow presence)' if (r >= .15 and lo > 0) else 'inconclusive'
    return 'supported (weak positive)' if (0 < r < .15 and lo > 0) else 'follows presence' if (r >= .15 and lo > 0) else 'does not follow (CI includes 0)' if lo <= 0 <= hi else 'negative'


AC = dict(H1='A1', H2='A2', H3='A3')
CONF = {}; REC = {}
for h, ac in AC.items():
    for pc in ('P1_box10', 'P2_box10'):
        recs = per_recorder(DD, pc, ac); res = pooled(recs, two_sided=(h == 'H2'))
        res['decision'] = decide(h, res); res['per_recorder'] = rec_table(recs)
        ps = [r['perm_p'] for r in res['per_recorder'] if 'perm_p' in r]
        for r, hb, bh in zip([r for r in res['per_recorder'] if 'perm_p' in r], adjust(ps, 'holm'), adjust(ps, 'bh')):
            r['perm_p_holm'] = round(float(hb), 4); r['perm_p_bh'] = round(float(bh), 4)
        CONF[f'{h}_{ac}_vs_{pc}'] = res; REC[(h, pc)] = res
        print(h, ac, pc, round(res['rho'], 3), [round(x, 3) for x in res['ci95']], 'p', res['perm_p'], res['decision'], flush=True)
# secondary acoustic metrics for H1 and the 25-km box and Saldanha alternative coordinate (sensitivity)
SENS = {}
for ac in ('A1_63', 'A1_125', 'A1b'):
    for pc in ('P1_box10', 'P2_box10'):
        r = pooled(per_recorder(DD, pc, ac)); SENS[f'H1_{ac}_vs_{pc}'] = r
for h, ac in AC.items():
    for pc in ('P1_box25', 'P2_box25'):
        r = pooled(per_recorder(DD, pc, ac), two_sided=(h == 'H2')); r['decision_if_primary'] = decide(h, r); SENS[f'{h}_{ac}_vs_{pc}'] = r
    DA = DD.copy(); m13 = DA.code == 13
    for pc in ('P1_box10', 'P2_box10'):
        DA.loc[m13, pc] = DA.loc[m13, pc + '_alt']
        recs = per_recorder(DA, pc, ac); r = pooled(recs, two_sided=(h == 'H2')); r['decision_if_primary'] = decide(h, r)
        r['saldanha_recorders'] = [x for x in rec_table(recs, boot=False) if x['recorder'].startswith('13_')]
        SENS[f'{h}_{ac}_vs_{pc}_saldanha_alternative_coordinate'] = r

# ------------------------------------------------------------------ E4 robustness
E4 = {}
for h, ac in AC.items():
    for pc in ('P1_c5', 'P2_c5', 'P1_c10', 'P2_c10', 'P1_c25', 'P2_c25', 'P1_dw25', 'P2_dw25',
               'P1_box10_lagm1', 'P1_box10_lagp1', 'P2_box10_lagm1', 'P2_box10_lagp1'):
        E4[f'{h}_{ac}_vs_{pc}'] = pooled(per_recorder(DD, pc, ac), perm=False)
    for pc in ('P1_box10', 'P2_box10'):
        E4[f'{h}_{ac}_vs_{pc}_rank_residual_after_month_and_weekday'] = pooled(per_recorder(DD, pc, ac, resid=True), perm=False)
for k, v in E4.items(): print('E4', k, round(v['rho'], 3), [round(x, 3) for x in v['ci95']])

# ------------------------------------------------------------------ E5 coverage
E5 = {}
for st, g in ALL.groupby('station'):
    E5[st] = dict(recorders=int(g.rk.nunique()), days_12_observed_hours=int(g.q12min.sum()), days_12_clock_hours=int(g.q12h.sum()),
                  first=str(g.date.min().date()), last=str(g.date.max().date()),
                  days_with_vessel_box10=int((g.P1_box10 > 0).sum()), days_with_vessel_c5=int((g.P1_c5 > 0).sum()),
                  median_peak_vessels_box10=float(g.P1_box10.median()), median_vessel_hours_box10=float(g.P2_box10.median()),
                  median_peak_moving_vessels_box10=float(g.P1_mvbox10.median()),
                  median_peak_vessels_box25=float(g.P1_box25.median()), median_vessel_hours_box25=float(g.P2_box25.median()),
                  max_peak_vessels_box10=float(g.P1_box10.max()))
    print('E5', st, E5[st], flush=True)

# ------------------------------------------------------------------ E1 clock offset (hourly cross-correlation)
def deseason(s):
    """s: Series on a full hourly index (NaN allowed). Minus a centred 7-day running median, then minus the hour-of-day mean."""
    r = s - s.rolling(168, center=True, min_periods=24).median()
    return r - r.groupby(r.index % 24).transform('mean')


E1 = {}; curves = {}
for rk, hs in hourly_store.items():
    n_days = int((DD.rk == rk).sum())
    if n_days < MIN_DAYS: continue
    code = hs['code']; hp = pres[(code, 'bay')][0]
    Lh = hs['L']; h0, h1 = int(Lh.index.min()) - 12, int(Lh.index.max()) + 12
    idx = np.arange(h0, h1 + 1)
    ac = deseason(Lh.reindex(idx)).to_numpy()
    days_ok = set(DD.loc[DD.rk == rk, 'dnum'])                           # hours of qualifying days only (presence side)
    res_r = {}
    for pname in ('dw25', 'c5', 'mvdw25'):                               # mvdw25: moving vessels (post-hoc P-b)
        pr = deseason(hp[pname].reindex(idx, fill_value=0.0).astype(float))
        prv = pr.to_numpy(); dayv = idx // 24
        inday = np.isin(dayv, list(days_ok))
        stats, ns = [], []
        uday = np.array(sorted(days_ok)); dpos = {d: i for i, d in enumerate(uday)}
        for L in LAGS:
            x = prv[max(0, -L): len(idx) - max(0, L)]; y = ac[max(0, L): len(idx) - max(0, -L)]
            dv = dayv[max(0, -L): len(idx) - max(0, L)]; ok = np.isfinite(x) & np.isfinite(y) & inday[max(0, -L): len(idx) - max(0, L)]
            x, y, dv = rankdata(x[ok]), rankdata(y[ok]), np.searchsorted(uday, dv[ok])
            k = len(uday)
            stats.append(np.stack([np.bincount(dv, minlength=k).astype(float), np.bincount(dv, x, k), np.bincount(dv, y, k),
                                   np.bincount(dv, x * x, k), np.bincount(dv, y * y, k), np.bincount(dv, x * y, k)]))
            ns.append(int(ok.sum()))
        ST = np.stack(stats)                                              # lags x 6 x days

        def corr(Wt):                                                     # Wt: draws x days (day multiplicities)
            s = np.einsum('bd,lkd->blk', Wt, ST); n, sx, sy, sxx, syy, sxy = [s[..., i] for i in range(6)]
            cov = sxy - sx * sy / n; return cov / np.sqrt((sxx - sx ** 2 / n) * (syy - sy ** 2 / n))
        rho = corr(np.ones((1, ST.shape[2])))[0]
        rng = np.random.default_rng(11)
        Wb = rng.multinomial(ST.shape[2], np.full(ST.shape[2], 1 / ST.shape[2]), size=a.n_boot_e1).astype(float)
        rb = corr(Wb)
        if not np.isfinite(rho).all():
            res_r[pname] = dict(note='presence constant at this site after de-seasoning; no cross-correlation'); continue
        Ls = LAGS[np.nanargmax(rb, 1)]; Lstar = int(LAGS[np.argmax(rho)])
        far = np.abs(LAGS - Lstar) >= 3
        res_r[pname] = dict(n_hours=ns[12], lag_star_h=Lstar, rho_at_lag_star=float(rho.max()),
                            lag_star_ci95=[float(np.percentile(Ls, 2.5)), float(np.percentile(Ls, 97.5))],
                            share_of_draws_at={str(l): float((Ls == l).mean()) for l in (-2, -1, 0, 1, 2, 3)},
                            prominence=float(rho.max() - rho[far].max()), rho_by_lag={str(int(l)): float(v) for l, v in zip(LAGS, rho)},
                            rho_lag0=float(rho[LAGS == 0][0]), rho_lag2=float(rho[LAGS == 2][0]))
        curves[(rk, pname)] = (rho, rb, ns[12])
    E1[rk] = dict(days=n_days, **res_r)
    if 'dw25' in res_r and 'lag_star_h' in res_r['dw25']:
        print('E1', rk[:55], 'dw25 L*', res_r['dw25']['lag_star_h'], res_r['dw25']['lag_star_ci95'], round(res_r['dw25']['rho_at_lag_star'], 3),
              'prom', round(res_r['dw25']['prominence'], 3), flush=True)
# pooled cross-correlation (weights = hours), bootstrap draws combined across recorders
E1_pooled = {}
for pname in ('dw25', 'c5', 'mvdw25'):
    ks = [k for k in curves if k[1] == pname]
    if not ks: continue
    w = np.array([curves[k][2] for k in ks], float)
    rho = sum(curves[k][0] * wi for k, wi in zip(ks, w)) / w.sum(); rb = sum(curves[k][1] * wi for k, wi in zip(ks, w)) / w.sum()
    Ls = LAGS[np.nanargmax(rb, 1)]; Lstar = int(LAGS[np.argmax(rho)]); far = np.abs(LAGS - Lstar) >= 3
    E1_pooled[pname] = dict(recorders=len(ks), lag_star_h=Lstar, lag_star_ci95=[float(np.percentile(Ls, 2.5)), float(np.percentile(Ls, 97.5))],
                            rho_at_lag_star=float(rho.max()), prominence=float(rho.max() - rho[far].max()),
                            share_of_draws_at={str(l): float((Ls == l).mean()) for l in (-2, -1, 0, 1, 2, 3)},
                            rho_by_lag={str(int(l)): float(v) for l, v in zip(LAGS, rho)},
                            rho_by_lag_ci95={str(int(l)): [float(np.percentile(rb[:, i], 2.5)), float(np.percentile(rb[:, i], 97.5))] for i, l in enumerate(LAGS)})
    print('E1 pooled', pname, E1_pooled[pname]['lag_star_h'], E1_pooled[pname]['lag_star_ci95'], round(E1_pooled[pname]['rho_at_lag_star'], 3), flush=True)
# consistency rule from the pre-registration: same L* within +-1 h across recorders with a clear peak
best = [(rk, v['dw25']) for rk, v in E1.items() if 'dw25' in v and 'lag_star_h' in v['dw25']]
lst = [v['lag_star_h'] for _, v in best]
E1_summary = dict(pooled=E1_pooled, lag_star_by_recorder={rk: v['lag_star_h'] for rk, v in best},
                  consistent_within_1h=bool(len(lst) and (max(lst) - min(lst) <= 2)))
pl = E1_pooled.get('dw25', {})
ci = pl.get('lag_star_ci95', [np.nan, np.nan])
if pl and ci[0] <= 2 <= ci[1] and not (ci[0] <= 0 <= ci[1]): LSTAR, why = 2, 'pooled CI includes +2 h and excludes 0'
elif pl and ci[0] <= 0 <= ci[1] and not (ci[0] <= 2 <= ci[1]): LSTAR, why = 0, 'pooled CI includes 0 and excludes +2 h'
else: LSTAR, why = None, 'pooled CI does not separate 0 from +2 h'
E1_summary['alignment_used_for_E3'] = dict(lag_h=LSTAR, reason=why)
print('E1 alignment', LSTAR, why)

# ------------------------------------------------------------------ E2 band spectrum
FREQ = [float(b) for b in BANDS]; SPEC = []
for b, f in zip(BANDS, FREQ):
    row = dict(band_hz=f)
    for pc in ('P1_box10', 'P2_box10'):
        r = pooled(per_recorder(DD, pc, f'b{b}'), perm=False)
        row[f'daily_rho_{pc}'] = r['rho']; row[f'daily_lo_{pc}'] = r['ci95'][0]; row[f'daily_hi_{pc}'] = r['ci95'][1]; row['daily_recorders'] = r['recorders']
    SPEC.append(row)
lag_h = LSTAR if LSTAR is not None else E1_pooled.get('dw25', {}).get('lag_star_h', 0)
hr_rho = {b: [] for b in BANDS}
for rk, hs in hourly_store.items():
    if (DD.rk == rk).sum() < MIN_DAYS: continue
    hp = pres[(hs['code'], 'bay')][0]['dw25']; days_ok = set(DD.loc[DD.rk == rk, 'dnum'])
    idx = np.arange(int(hs['L'].index.min()), int(hs['L'].index.max()) + 1)
    p = deseason(hp.reindex(idx - lag_h, fill_value=0.0).set_axis(idx).astype(float))   # presence at UTC hour t, acoustic at t + lag
    inday = np.isin((idx - lag_h) // 24, list(days_ok))
    for b in BANDS:
        y = deseason(hs['band_db'][b].reindex(idx)).to_numpy(); x = p.to_numpy(); ok = np.isfinite(x) & np.isfinite(y) & inday
        if ok.sum() > 48 and np.std(x[ok]) > 0: hr_rho[b].append((ok.sum(), _r(rankdata(x[ok]), rankdata(y[ok]))))
for row, b in zip(SPEC, BANDS):
    v = [t for t in hr_rho[b] if np.isfinite(t[1])]
    row['hourly_rho_dw25_at_lag'] = float(sum(n * r for n, r in v) / sum(n for n, _ in v)) if v else np.nan
    row['hourly_lag_h'] = lag_h; row['hourly_recorders'] = len(v)
SP = pd.DataFrame(SPEC)
print(SP.round(3).to_string())

# ------------------------------------------------------------------ E3 event alignment
EV = pd.concat(e3_store, ignore_index=True)
qual = set(zip(DD.rk, DD.dnum)); EV = EV[[(r, h // 24) in qual for r, h in zip(EV.rk, EV.h)]].copy()
EV['ym'] = pd.to_datetime(EV.h * 3600, unit='s').dt.strftime('%Y-%m'); EV['day'] = EV.rk + '|' + (EV.h // 24).astype(str)


def mh_rr(df, grp):
    s = df.groupby(['rk', 'ym']).apply(lambda g: pd.Series(dict(a=(g[grp] & g.ais).sum(), m1=g[grp].sum(), c=(~g[grp] & g.ais).sum(), m0=(~g[grp]).sum())),
                                       include_groups=False)
    s = s[(s.m1 > 0) & (s.m0 > 0)]; N = s.m1 + s.m0
    num = (s.a * s.m0 / N).sum(); den = (s.c * s.m1 / N).sum()
    return (num / den if den > 0 else np.nan), s


E3 = {}
for L in sorted({0, 2} | ({LSTAR} if LSTAR is not None else set())):
    ais = []
    for code in EV.code.unique():
        hp = pres[(code, 'bay')][0]['c5']; m = EV.code == code
        ais.append(pd.Series((EV.loc[m, 'h'] - L).map(hp).fillna(0).to_numpy() > 0, index=EV.index[m]))
    EV['ais'] = pd.concat(ais).reindex(EV.index)
    for grp in ('det', 'rise'):
        rr, s = mh_rr(EV, grp)
        # day-cluster bootstrap on per-day sufficient counts within strata
        dd = EV.groupby(['rk', 'ym', 'day']).apply(lambda g: pd.Series(dict(a=(g[grp] & g.ais).sum(), m1=g[grp].sum(), c=(~g[grp] & g.ais).sum(), m0=(~g[grp]).sum())), include_groups=False).reset_index()
        rng = np.random.default_rng(5); days = dd.day.unique(); bs = []
        dmap = {d: i for i, d in enumerate(days)}; di = dd.day.map(dmap).to_numpy()
        for _ in range(1000):
            wgt = np.bincount(rng.integers(0, len(days), len(days)), minlength=len(days))[di]
            t = dd[['a', 'm1', 'c', 'm0']].mul(wgt, axis=0); t['rk'] = dd.rk; t['ym'] = dd.ym
            q = t.groupby(['rk', 'ym'])[['a', 'm1', 'c', 'm0']].sum(); q = q[(q.m1 > 0) & (q.m0 > 0)]; N = q.m1 + q.m0
            den = (q.c * q.m1 / N).sum(); bs.append((q.a * q.m0 / N).sum() / den if den > 0 else np.nan)
        E3[f'lag{L}h_{grp}'] = dict(rr_mh=float(rr), ci95=[float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))],
                                    hours_with_event=int(s.m1.sum()), hours_without=int(s.m0.sum()),
                                    p_ais_given_event=float(s.a.sum() / s.m1.sum()), p_ais_given_none=float(s.c.sum() / s.m0.sum()),
                                    strata=int(len(s)))
        print('E3', L, grp, E3[f'lag{L}h_{grp}'], flush=True)

# ------------------------------------------------------------------ post-hoc checks (PREREG_GFW.md amendment 2)
POST = {}
for h, ac in AC.items():
    two = h == 'H2'
    # P-a: days with an observed minute in >= 12 clock hours (adds the duty-cycled St Francis recorder)
    QA = ALL[ALL.q12h].reset_index(drop=True); recs = per_recorder(QA, 'P1_box10', ac); r = pooled(recs, two_sided=two)
    r['decision_if_primary'] = decide(h, r); r['per_recorder'] = rec_table(recs, boot=False)
    POST[f'Pa_{h}_{ac}_vs_P1_box10_days_with_12_clock_hours'] = r
    # P-b: moving vessels
    for pc in ('P1_mvbox10', 'P2_mvbox10', 'P1_mvdw25'):
        recs = per_recorder(DD, pc, ac); r = pooled(recs, two_sided=two); r['decision_if_primary'] = decide(h, r)
        r['per_recorder'] = rec_table(recs); POST[f'Pb_{h}_{ac}_vs_{pc}_moving_vessels'] = r
    # P-d: acoustic day = export time - 2 h
    for pc in ('P1_box10', 'P2_box10'):
        r = pooled(per_recorder(SHIFT, pc, ac), two_sided=two); r['decision_if_primary'] = decide(h, r)
        POST[f'Pd_{h}_{ac}_vs_{pc}_day_shift_minus_2h'] = r
for k, v in POST.items(): print('POST', k, round(v['rho'], 3), [round(x, 3) for x in v['ci95']], 'p', v.get('perm_p'), v.get('decision_if_primary'), flush=True)
# P-c: percentile of the hour's presence within its recorder x year-month, at lag +2 h
xs = {k: [] for k in ('dw25', 'mvbox10')}
for code in EV.code.unique():
    m = EV.code == code
    for k in xs: xs[k].append(pd.Series((EV.loc[m, 'h'] - 2).map(pres[(code, 'bay')][0][k]).fillna(0).to_numpy(), index=EV.index[m]))
for k in xs:
    EV[f'x_{k}'] = pd.concat(xs[k]).reindex(EV.index)
    EV[f'pct_{k}'] = EV.groupby(['rk', 'ym'])[f'x_{k}'].rank(pct=True, method='average')
for k in xs:
    for grp in ('det', 'rise'):
        e = EV[EV[grp]]; per_day = e.groupby('day')[f'pct_{k}'].agg(['sum', 'size']).to_numpy(float)
        rng = np.random.default_rng(7); idx = rng.integers(0, len(per_day), (1000, len(per_day)))
        bs = per_day[idx, 0].sum(1) / per_day[idx, 1].sum(1)
        ne = EV[~EV[grp]][f'pct_{k}'].mean()
        POST[f'Pc_{grp}_hours_presence_percentile_{k}_lag2h'] = dict(mean_percentile=float(per_day[:, 0].sum() / per_day[:, 1].sum()),
                                                                       ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                                                                       mean_percentile_other_hours=float(ne), hours=int(len(e)), days=int(len(per_day)))
        print('POST Pc', grp, k, POST[f'Pc_{grp}_hours_presence_percentile_{k}_lag2h'], flush=True)

# ------------------------------------------------------------------ outputs
keep = ['station', 'recorder', 'date', 'obs_min', 'obs_hours', 'q12min', 'q12h'] + [c for c in ALL.columns if c.startswith(('P1_', 'P2_'))] + \
       ['A1', 'A1_63', 'A1_125', 'A1b', 'n_win', 'n_det', 'win_obs_min', 'A2', 'A3']
out = ALL[keep].copy(); out['date'] = out.date.dt.strftime('%Y-%m-%d'); out = out.sort_values(['station', 'recorder', 'date'])
with open('results/gfw_daily.csv', 'w') as f:
    f.write(f'# {CREDIT}. {ATTRIB}\n')
    f.write('# Derived values only. P1 = peak vessels present in any UTC hour of the day; P2 = vessel-hours; region suffix: box10/box25 = '
            'square of half-width 10/25 km, c5/c10/c25 = circle of radius 5/10/25 km, dw25 = sum of vessels/max(distance,1 km) within 25 km; '
            'mvbox10/mvdw25 = moving vessels only (post-hoc; vessels not in the same 3x3 cells the hour before); '
            '_lagm1/_lagp1 = presence of the previous/next day; _alt = Saldanha alternative coordinate. q12min = >= 12 observed hours '
            '(pre-registered day rule), q12h = observed minutes in >= 12 clock hours (post-hoc). Acoustic: A1 = daily median of the '
            '63.1+125.9 Hz energy-mean minute level minus the recorder median (dB), A1_63/A1_125 single bands, A1b = L50-L90 within the day (dB), '
            'A2 = detections (evidence > 0.5) per observed hour, A3 = energy-rule daily mean share. Day = export-clock date treated as UTC.\n')
    out.round(5).to_csv(f, index=False)
SP.round(5).to_csv('results/gfw_band_spectrum.csv', index=False)
json.dump(dict(credit=CREDIT, alignment_lags_h=[int(x) for x in LAGS], method='PREREG_GFW.md E1', recorders=E1, **E1_summary),
          open('results/gfw_clock_offset.json', 'w'), indent=1)
DEP = ['Distinct vessels per day (P1 as first written) replaced by peak vessels in any hour: the API answers group-by VESSEL_ID/MMSI with '
       'HTTP 404 "temporarily unavailable" (PREREG_GFW.md amendment 1, before download).',
       'Hourly presence pulled for every station, so E1 uses every recorder with >= 10 qualifying days, not only the best covered.',
       'E3 risk ratio has a ceiling (>= 1 vessel within 5 km in ~93% of hours); post-hoc P-c added (amendment 2).',
       'Post-hoc checks P-a to P-d (amendment 2) were written after the first run and are reported under post_hoc only.']
V = dict(credit=CREDIT, attribution=ATTRIB, license='CC BY-NC 4.0 (non-commercial use only)', prereg='PREREG_GFW.md', departures=DEP,
         dataset=dict(id='public-global-presence:v5.0', coverage='2012-01-01 to 2026-12-06', resolution='hourly, 0.01 deg cells, group-by FLAG'),
         settings=dict(min_observed_hours_per_day=12, min_days_to_pool=MIN_DAYS, n_perm=a.n_perm, n_boot=a.n_boot,
                       permutation='presence shuffled among days of the same recorder and year-month', pooling='weighted mean of within-recorder Spearman rho, weights = days; CI by station-cluster bootstrap',
                       energy_rule_floor_percentile=FLOOR_P, day='UTC date = export-clock date (clock offset unverified; see E1)'),
         coverage=dict(stations=int(DD.station.nunique()), recorders=int(DD.rk.nunique()), station_days=int(DD.groupby('station').date.nunique().sum()),
                       recorder_days=int(len(DD)), recorders_pooled=int(DD.groupby('rk').size().ge(MIN_DAYS).sum())),
         confirmatory=CONF, confirmatory_sensitivity=SENS,
         exploratory=dict(E1_clock_offset='results/gfw_clock_offset.json', E1_summary=E1_summary,
                          E2_band_spectrum=dict(file='results/gfw_band_spectrum.csv',
                                                peak_daily_band_hz=float(SP.band_hz[SP.daily_rho_P1_box10.idxmax()]),
                                                mean_rho_31_250Hz=float(SP[SP.band_hz <= 251.2].daily_rho_P1_box10.mean()),
                                                mean_rho_above_1kHz=float(SP[SP.band_hz >= 1000].daily_rho_P1_box10.mean())),
                          E3_event_alignment=E3, E4_robustness=E4, E5_coverage=E5),
         post_hoc=POST)
json.dump(V, open('results/gfw_validation.json', 'w'), indent=1, default=float)
print('wrote results/gfw_daily.csv, gfw_validation.json, gfw_clock_offset.json, gfw_band_spectrum.csv')

sys.path.insert(0, 'scripts'); import gfw_fig; gfw_fig.main()                     # figures/fig_gfw.png
