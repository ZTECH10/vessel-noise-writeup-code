"""Figures of the write-up, numbered as in the paper, from results/ files (the window figures run the 8 models on a few windows).

Body: 1 transfer ladder and detection by background · 2 band excess · 3 a held-out stretch over three days (network and
baseline) · 4 maps and per-station rates · 5 four real cases.
Appendix: A1 band evidence · A2 gallery of six detections.
All figures are drawn about 7 in wide with text of at least 9 pt; an automatic check refuses any figure whose text would print below
7.5 pt at the text width (15 cm), or touches data, other text or an axis spine.
Usage: python scripts/30_figures.py --data $SA --runs <8 run dirs>
"""
import argparse, json, os, sys
import numpy as np, pandas as pd, torch
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.ticker import FixedLocator, NullFormatter, FuncFormatter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from wu.model import feats_for
from wu.sa_lib import B as BANDS
from wu.realwin import iter_recorders, window_keep, stack, blank_above_nyquist, load_models

ap = argparse.ArgumentParser(); ap.add_argument('--data', required=True); ap.add_argument('--runs', nargs='+', required=True)
a = ap.parse_args()
os.makedirs('figures', exist_ok=True)
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['DejaVu Serif'], 'font.size': 9.5, 'axes.titlesize': 9.5,
                     'axes.titleweight': 'bold', 'axes.labelsize': 9.5, 'axes.spines.top': False, 'axes.spines.right': False,
                     'legend.fontsize': 9, 'xtick.labelsize': 9, 'ytick.labelsize': 9, 'savefig.dpi': 300, 'savefig.bbox': 'tight'})
W = 6.7
BLUE, ORANGE, GREY, RED, GREEN = '#1f5f8b', '#e07b24', '#8a96a3', '#c0392b', '#2e8b57'
SEA = LinearSegmentedColormap.from_list('sea', ['#eef6fb', '#7fb8da', '#1f5f8b', '#0b2e4a'])
J = lambda f: json.load(open(f'results/{f}'))


# ---------- hard rule: no text may touch data or other text (checked on every figure before saving) ----------
from matplotlib.transforms import Bbox
from matplotlib.path import Path
from matplotlib.text import Annotation, Text
from matplotlib.spines import Spine
import matplotlib.collections as mcoll, matplotlib.lines as mlines, matplotlib.patches as mpatches, matplotlib.image as mimage
FAILS = []; TAX = {}


def _all_axes(fig):
    out, stack_ = [], list(fig.axes)
    while stack_:
        ax_ = stack_.pop(0)
        if ax_ in out: continue
        out.append(ax_); stack_ += list(getattr(ax_, 'child_axes', []))
    return out


def _tbox(t, r):
    """The text's own box (an Annotation's extent would include its arrow), padded 2 px."""
    if isinstance(t, Annotation): t.update_positions(r)
    return Text.get_window_extent(t, r).padded(2)


def _texts(fig, r):
    out = []
    def add(t, name):
        if t is not None and t.get_visible() and t.get_text().strip(): out.append((name.replace('\n', '/'), t, _tbox(t, r)))
        if out and out[-1][1] is t: TAX[id(t)] = getattr(t, 'axes', None)
    for t in fig.texts: add(t, f'figure text "{t.get_text()[:25]}"')
    for i, ax_ in enumerate(_all_axes(fig)):
        if not ax_.get_visible(): continue
        for t in (ax_.title, ax_._left_title, ax_._right_title): add(t, f'axes{i} title "{t.get_text()[:25]}"')
        for axis, nm in ((ax_.xaxis, 'x'), (ax_.yaxis, 'y')):
            if not axis.get_visible() or not ax_.axison: continue
            add(axis.label, f'axes{i} {nm}label "{axis.label.get_text()[:25]}"')
            for tk in axis._update_ticks():
                for lab in (tk.label1, tk.label2):
                    if tk.get_visible() and lab.get_visible(): add(lab, f'axes{i} {nm}tick "{lab.get_text()}"')
        for t in ax_.texts: add(t, f'axes{i} text "{t.get_text()[:25]}"')
        lg = ax_.get_legend()
        if lg is not None and lg.get_visible(): out.append((f'axes{i} legend', lg, lg.get_window_extent(r).padded(2)))
    for lg in fig.legends: out.append(('figure legend', lg, lg.get_window_extent(r).padded(2)))
    return out


def _data(fig):
    out = []
    for i, ax_ in enumerate(_all_axes(fig)):
        for c in ax_.get_children():
            if not c.get_visible() or c is ax_.patch or isinstance(c, Spine): continue
            if isinstance(c, (mlines.Line2D, mcoll.Collection, mimage.AxesImage)) or (isinstance(c, mpatches.Patch) and not isinstance(c, mpatches.Shadow)):
                out.append((f'axes{i} {type(c).__name__}', c, None))
            elif isinstance(c, Annotation) and c.arrow_patch is not None:
                out.append((f'axes{i} arrow', c.arrow_patch, c))
        for ch in getattr(ax_, 'child_axes', []):
            out.append((f'axes{i} inset', ch.patch, ('inset', ax_)))
        if ax_.axison and ax_.get_visible():
            for nm_, sp in ax_.spines.items():
                if sp.get_visible(): out.append((f'axes{i} spine {nm_}', sp, None))
    return out


def _covered(t_ax, c):
    """Data of a parent axes hidden under the child axes that holds the text."""
    c_ax = getattr(c, 'axes', None)
    return t_ax is not None and c_ax is not None and t_ax is not c_ax and t_ax in getattr(c_ax, 'child_axes', [])


def _pts(xy, rad, bb):
    xy = np.asarray(xy)
    if not len(xy): return False
    return bool(((xy[:, 0] + rad >= bb.x0) & (xy[:, 0] - rad <= bb.x1) & (xy[:, 1] + rad >= bb.y0) & (xy[:, 1] - rad <= bb.y1)).any())


def _hit(c, bb, r, dpi):
    if c.get_clip_on() and c.get_clip_box() is not None:
        bb = Bbox.intersection(bb, c.get_clip_box())
        if bb is None: return False
    if isinstance(c, mlines.Line2D):
        tp = c.get_transform().transform_path(c.get_path())
        if str(c.get_linestyle()).lower() not in ('none', '', ' ') and c.get_linewidth() > 0 and len(tp.vertices) > 1 and tp.intersects_bbox(bb, filled=False): return True
        if str(c.get_marker()).lower() not in ('none', '', ' '): return _pts(tp.vertices, c.get_markersize() * dpi / 72 / 2, bb)
        return False
    if isinstance(c, mcoll.PathCollection):
        off = c.get_offset_transform().transform(c.get_offsets()); s = c.get_sizes()
        return _pts(off, (np.sqrt(s.max()) if len(s) else 0) * dpi / 72 / 2, bb)
    if isinstance(c, (mcoll.LineCollection, mcoll.PolyCollection)):
        filled = not isinstance(c, mcoll.LineCollection)
        return any(c.get_transform().transform_path(p).intersects_bbox(bb, filled=filled) for p in c.get_paths())
    if isinstance(c, mpatches.Patch) and c.axes is not None and c is c.axes.patch:
        return Bbox.intersection(bb, c.axes.get_window_extent(r)) is not None
    if isinstance(c, mpatches.FancyArrowPatch):     # CLOSEPOLY vertices are (0, 0): test each sub-polygon
        return any(Path(pg).intersects_bbox(bb, filled=False) for pg in c.get_transform().transform_path(c.get_path()).to_polygons(closed_only=False))
    if isinstance(c, mpatches.Patch) and not isinstance(c, mpatches.FancyArrowPatch):
        return c.get_transform().transform_path(c.get_path()).intersects_bbox(bb, filled=bool(c.get_fill()))
    e = c.get_window_extent(r)
    return Bbox.intersection(bb, e) is not None


def check(fig, name):
    fig.canvas.draw(); r = fig.canvas.get_renderer(); T = _texts(fig, r); Dt = _data(fig); hits = []
    for j, (n1, t1, b1) in enumerate(T):
        for n2, t2, b2 in T[j + 1:]:
            if Bbox.intersection(b1, b2) is not None: hits.append(f'{n1}  x  {n2}')
        for n2, c, owner in Dt:
            t_ax = TAX.get(id(t1))
            if owner is t1 or _covered(t_ax, c): continue
            if isinstance(owner, tuple) and t_ax is not owner[1]: continue    # an inset counts only for its parent's texts
            if _hit(c, b1, r, fig.dpi): hits.append(f'{n1}  x  {n2}')
    from matplotlib.legend import Legend
    scale = 5.906 / fig.get_tightbbox(r).width          # printed at the 15 cm text width
    for n1, t1, _ in T:
        sizes = ([x.get_fontsize() for x in t1.get_texts()] + ([t1.get_title().get_fontsize()] if t1.get_title().get_text() else [])
                 if isinstance(t1, Legend) else [t1.get_fontsize()])
        need = 7.5
        if min(sizes) * scale < need - 1e-6: hits.append(f'{n1} prints at {min(sizes) * scale:.1f} pt (< {need})')
    for h_ in hits: print(f'  OVERLAP {name}: {h_}')
    FAILS.extend(f'{name}: {h_}' for h_ in hits)
    print(f'  check {name}: {len(T)} text items, {len(Dt)} data artists and spines, printed at {scale:.2f}×, {len(hits)} problems')


def place_labels(fig, ax, items, fs=9, leaders=True):
    """Annotate (text, x, y) points where the text touches no data artist and no other text, stays inside ax and is unambiguous
    (clearly nearer its own point than any other); otherwise further out with a thin leader line to its point."""
    fig.canvas.draw(); r = fig.canvas.get_renderer(); placed = []
    dirs = [(1, 0), (-1, 0), (0, 1), (0, -1), (.7, .7), (-.7, .7), (.7, -.7), (-.7, -.7), (.9, .4), (-.9, .4), (.9, -.4), (-.9, -.4)]
    x0_, x1_ = sorted(ax.get_xlim()); y0_, y1_ = sorted(ax.get_ylim())
    P = {txt: ax.transData.transform((x, y)) for txt, x, y in items}
    for txt, x, y in items:
        if not (x0_ <= x <= x1_ and y0_ <= y <= y1_): continue
        data = [(n, c, o) for n, c, o in _data(fig) if not _covered(ax, c) and not (isinstance(o, tuple) and o[1] is not ax)]
        others = [b for _, _, b in _texts(fig, r)] + placed; axb = ax.get_window_extent(r); t = None
        for leader, dists in ((False, (7, 9, 11, 14, 18)),) + (((True, (24, 30, 38, 46, 56, 66)),) if leaders else ()):
            for d in dists:
                for dx, dy in dirs:
                    kw = dict(arrowprops=dict(arrowstyle='-', color='#555', lw=.6, shrinkA=1, shrinkB=4)) if leader else {}
                    t = ax.annotate(txt, (x, y), xytext=(dx * d, dy * d), textcoords='offset points', fontsize=fs, ha='center', va='center', **kw)
                    bb = _tbox(t, r)
                    ok = bb.x0 >= axb.x0 and bb.x1 <= axb.x1 and bb.y0 >= axb.y0 and bb.y1 <= axb.y1
                    if ok and not leader:
                        cx, cy = (bb.x0 + bb.x1) / 2, (bb.y0 + bb.y1) / 2; own = np.hypot(cx - P[txt][0], cy - P[txt][1])
                        ok = all(own < .75 * np.hypot(cx - q[0], cy - q[1]) for k, q in P.items() if k != txt)
                    if ok and leader:
                        lp = [Path(pg) for pg in t.arrow_patch.get_transform().transform_path(t.arrow_patch.get_path()).to_polygons(closed_only=False)]
                        ok = not any(q.intersects_bbox(b, filled=False) for q in lp for b in others)
                        if ok:   # sample the leader; tiny boxes must touch no data
                            pts = np.concatenate([np.linspace(q.vertices[0], q.vertices[-1], 14) for q in lp])
                            ok = not any(_hit(c, Bbox.from_bounds(px_ - 1, py_ - 1, 2, 2), r, fig.dpi) for px_, py_ in pts for _, c, _ in data)
                    if ok and not any(_hit(c, bb, r, fig.dpi) for _, c, _ in data) and all(Bbox.intersection(bb, b) is None for b in others):
                        placed.append(bb); break
                    t.remove(); t = None
                if t is not None: break
            if t is not None: break
        if t is None: print(f'  no free spot for label {txt}'); FAILS.append(f'label {txt}')


def save(fig, path):
    check(fig, os.path.basename(path)); fig.savefig(path); plt.close(fig)

FREQ = np.array([float(b) for b in BANDS]); TICKS = [31.6, 100, 316.2, 1000, 3162.3, 7943.3]; TL = ['32', '100', '316', '1k', '3.2k', '7.9k']
hb, tw, board, SS = J('heldout_blocks.json'), J('train_world.json'), J('board.json'), J('station_summary.json')


def short_unit(rec):
    """One naming scheme everywhere: the unit's serial number as written in its file name ("unit 5708"); SM2M has none."""
    r = rec.rsplit('.', 2)[0]; p = r.replace('.', '_').split('_')
    if r.startswith('SM2M'): return 'SM2M'
    if r.startswith('URN') or r.startswith('ST'): return p[-1] if r.startswith('URN.') else p[1]
    return p[0]


# ---------- Fig 1: a) transfer ladder, b) detection by background level ----------
unseen = J('unseen_vessel.json') if os.path.exists('results/unseen_vessel.json') else None
sp = [v for k, v in hb['by_station'].items() if 'Sea_Point' in k][0]
rungs = ['Training\ntime', 'Held-out\ntime', 'Left-out\nstation', 'Organisers\'\nmixtures', 'Unheard\nvessels']
g3 = [tw['seen_backgrounds_ensemble_rmse'], hb['overall']['ensemble (8 models)']['rmse'], sp['ens'], 1 - board['g3_ens8']['score'],
      unseen['rmse_unheard_vessel'] if unseen else np.nan]
STN = json.load(open('colab/results/results_station.json'))           # leave-station-out test (colab/PREREGISTRATION_STATION.md)
gp_ = STN['pooled']['groups']; GG = STN['groups']
st_R = float(np.exp(np.mean([np.log(GG[g]['rmse_R']) for g in gp_]))); st_S = float(np.exp(np.mean([np.log(GG[g]['rmse_S']) for g in gp_])))   # geometric means: ratio = pooled 1.19
fig = plt.figure(figsize=(W, 2.7)); gs_ = fig.add_gridspec(2, 2, width_ratios=[2.75, 1], height_ratios=[1.6, 1], wspace=.3, hspace=.15)
ax = fig.add_subplot(gs_[:, 0]); x = np.array([0, 1, 2, 3, 4.15])
ax.plot(x[:2], g3[:2], marker='o', color=BLUE, lw=2, label='eight models')
ax.plot([3], [g3[3]], marker='o', color=BLUE, ls='none')                       # organisers' mixtures (leaderboard)
pair = lambda xp, lo, hi, l_lo, l_hi, side: (ax.plot([xp, xp], [lo, hi], color=BLUE, lw=1, ls=':'),
    ax.plot([xp, xp], [lo, hi], marker='o', mfc='white', mec=BLUE, mew=2, ms=7, ls='none'),
    ax.annotate(l_hi, (xp, hi), xytext=(9 * side, 4), textcoords='offset points', ha='left' if side > 0 else 'right', va='bottom', color=BLUE, fontsize=9),
    ax.annotate(l_lo, (xp, lo), xytext=(9 * side, -4), textcoords='offset points', ha='left' if side > 0 else 'right', va='top', color=BLUE, fontsize=9))
pair(2, st_R, st_S, 'heard', 'left out', -1)                                    # same windows, pooled over the gate-passing groups
ax.plot([], [], marker='o', mfc='white', mec=BLUE, mew=2, ms=7, ls='none', label='one model each')
if unseen:
    pair(x[4], unseen['rmse_trained_vessel'], g3[4], 'trained on', 'unheard', -1)
else: ax.text(4, .05, 'pending', ha='center', color=BLUE)
ci = hb['overall']['ensemble (8 models)']['ci_block']; ax.vlines(1, ci[0], ci[1], color=BLUE, lw=3, alpha=.5)
ax.set_yscale('log'); ax.yaxis.set_major_locator(FixedLocator([.01, .02, .05, .1, .2])); ax.set_yticklabels(['0.01', '0.02', '0.05', '0.1', '0.2'])
ax.yaxis.set_minor_formatter(NullFormatter()); ax.set_ylim(.01, .35)
ax.set_xticks(x, rungs, fontsize=8.4); ax.set_xlim(-.45, 4.65); ax.set_ylabel('error (RMSE)'); ax.legend(frameon=False, loc='upper left', fontsize=9, handlelength=1.6); ax.set_title('a) Error, familiar to unfamiliar', loc='left')
db = J('detection_vs_background.json'); Qs = list(db['by_quartile'])
a1 = fig.add_subplot(gs_[0, 1]); a2 = fig.add_subplot(gs_[1, 1], sharex=a1)
for b_, c, lab in (('0.01-0.05', GREY, '0.01–0.05'), ('0.05-0.2', '#7fb8da', '0.05–0.2'), ('>0.2', BLUE, '> 0.2')):
    a1.plot(range(4), [db['by_quartile'][q][f'detect_{b_}'] * 100 for q in Qs], marker='o', color=c, label=lab)
a1.set_ylim(30, 101.5); a1.set_ylabel('detected %'); a1.set_yticks([80, 90, 100])
a1.legend(frameon=False, loc='lower right', fontsize=9, handlelength=1.1, handletextpad=.3, borderaxespad=.2, title='share', title_fontsize=9)
HL1 = a1.get_legend_handles_labels()
a1.set_title('b) Detection by background', loc='left'); plt.setp(a1.get_xticklabels(), visible=False)
a2.plot(range(4), [db['by_quartile'][q]['false_alarm'] * 100 for q in Qs], marker='s', color=RED)
a2.set_ylim(0, 3); a2.set_yticks([1, 2]); a2.set_ylabel('false\nalarms %')
a2.set_xticks(range(4), ['quietest', '2nd', '3rd', 'loudest']); [t_.set_pad(16) for t_ in a2.xaxis.get_major_ticks()[1::2]]; a2.set_xlim(-.55, 3.4); a2.set_xlabel('background quarter\n(own recorder)')
save(fig, 'figures/fig1_ladder.png')

# ---------- Fig 3: what it listens to: a) level or spectral shape (results/interp_level_shape.json, PREREG_INTERP.md),
#            b) band excess of added passages and real detections ----------
LS = J('interp_level_shape.json'); ex, eb = J('excess_spectra.json'), J('event_bands.json')
fig, (axa, ax) = plt.subplots(1, 2, figsize=(W, 2.35), gridspec_kw=dict(width_ratios=[1, 1.1], wspace=.42))
conds = ['-12 dB', '+12 dB', '-6 dB/dec', '-3 dB/dec', '+3 dB/dec', '+6 dB/dec']      # ±6 dB level: in the JSON
xl = ['−12', '+12', '−6', '−3', '+3', '+6']
xq = np.array([0, 1.2, 2.7, 3.7, 4.7, 5.7])
for key, col, mk_, lab, dx in (('heldout_val_B2', BLUE, 'o', 'held-out mixtures', -.13), ('real_detections', ORANGE, 's', 'real detections', .13)):
    v = np.array([LS[key]['conditions'][c]['abs_net'] for c in conds])
    axa.errorbar(xq + dx, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt=mk_, color=col, ms=4.5, lw=1.2, capsize=0, label=lab)
axa.set_yscale('log'); axa.set_xticks(xq, xl); axa.set_xlim(-.6, 6.3); axa.set_ylim(2e-4, 1.2)
axa.set_yticks([1e-3, 1e-2]); axa.set_yticklabels(['0.001', '0.01']); axa.yaxis.set_minor_formatter(NullFormatter())
axa.set_ylabel('mean change of share')
axa.set_title('a) Level or spectral shape?', loc='left')
sd = [LS['real_detections']['conditions'][c]['still_detected'][0] for c in conds]
for xi, v in zip(xq, sd): axa.text(xi, .8, f'{100 * v:.0f}', transform=axa.get_xaxis_transform(), ha='center', va='center', color='#333333')
axa.text(2.8, .93, '% of real detections kept:', transform=axa.get_xaxis_transform(), ha='center', va='center', color='#555555', fontsize=9)
axa.text(.6, -.16, 'level (dB)', transform=axa.get_xaxis_transform(), ha='center', va='top')
axa.text(4.1, -.16, 'tilt (dB/decade)', transform=axa.get_xaxis_transform(), ha='center', va='top')
axa.axvline(1.95, color=GREY, lw=.6, ls=':', ymax=.66)
axa.legend(frameon=False, loc='upper center', bbox_to_anchor=(.5, -.32), ncol=1, handletextpad=.3, fontsize=9)
for k, c, lab in (('>0.2', BLUE, 'added, share > 0.2'), ('0.05-0.2', '#7fb8da', 'added, 0.05–0.2')):
    r = ex['ranges'][k]; ax.plot(FREQ, r['difference'], color=c, lw=2, label=lab)
    ax.fill_between(FREQ, r['ci95'][0], r['ci95'][1], color=c, alpha=.25)
e = eb['band_excess']; ax.plot(FREQ, e['difference'], color=RED, lw=2, label='real detections')
ax.fill_between(FREQ, e['ci95'][0], e['ci95'][1], color=RED, alpha=.2)
ax.axhline(0, color='k', lw=.6); ax.set_xscale('log'); ax.set_xticks([32, 316, 3162], ['32', '316', '3.2k']); ax.set_xlabel('band centre (Hz)')
ax.xaxis.set_minor_formatter(NullFormatter())
ax.set_ylabel('band excess (dB)'); ax.set_ylim(-7, 18); ax.set_title('b) Which bands rise', loc='left')
ax.legend(frameon=False, loc='upper center', bbox_to_anchor=(.5, -.32), ncol=2, fontsize=9, handlelength=1.4, columnspacing=.9)
save(fig, 'figures/fig3_listen.png')

# ---------- shared: real windows with held-out flag ----------
D = pd.read_parquet('results/real_windows_G3.parquet'); D['ev'] = D.evidence > .5
B = pd.read_csv('results/blocks.csv', parse_dates=['start']); B['rk'] = B.station + '|' + B.recorder; D['rk'] = D.station + '|' + D.recorder
t0 = B[B.block == 0].set_index('rk').start
D['block'] = ((D.t_start - D.rk.map(t0)).dt.total_seconds() // 60 // (9 * 1440)).astype(int)
D = D.merge(B[['rk', 'block', 'held_out']], on=['rk', 'block'])
models = load_models(a.runs, 'cpu')


def cells(W_):
    t = torch.from_numpy(W_[None].astype(np.float32)); fs = []
    with torch.no_grad():
        for m in models:
            X, _, _ = feats_for(m)(t); f, _ = m(X); fs.append(f.float().numpy()[0])
    return np.where(np.isfinite(W_), np.mean(fs, 0), np.nan)


# ---------- Fig 4: a held-out stretch of three days ----------
cont = {k for k, v in SS.items() if v['schedule_group'] == 'continuous'}
H = D[D.held_out & D.station.isin(cont)].copy(); H['day'] = H.t_start.dt.normalize()
g = H.groupby(['station', 'recorder', 'day']).ev.sum().reset_index()
g['ev3'] = g.groupby(['station', 'recorder']).ev.transform(lambda s: s.rolling(3, min_periods=3).sum())
best = g.sort_values(['ev3', 'day']).dropna().iloc[-1]
d1 = best.day + pd.Timedelta(days=1); d0 = d1 - pd.Timedelta(days=3)
seg = D[(D.station == best.station) & (D.recorder == best.recorder) & (D.t_start >= d0) & (D.t_start < d1)].sort_values('t_start')
gr = next(iter_recorders(a.data, stations={best.station}, recorders={best.recorder}))
i0 = int((d0 - gr['t0']) / pd.Timedelta(minutes=1)); Xs = blank_above_nyquist(gr['X'][max(i0, 0):i0 + 3 * 1440], gr['recorder'])
tt = d0 + pd.to_timedelta(np.arange(len(Xs) + 1), unit='min')
fig, axs = plt.subplots(3, 1, figsize=(W, 2.05), sharex=True, gridspec_kw=dict(height_ratios=[1.3, 1.1, 1], hspace=.45))
im = axs[0].pcolormesh(tt, np.arange(26), Xs.T, cmap='magma', shading='flat')
axs[0].set_yticks([0.5, 9.5, 24.5], ['32', '200', '7.9k']); axs[0].set_ylabel('band (Hz)')
cb = fig.colorbar(im, cax=axs[0].inset_axes([1.012, 0, .015, 1])); cb.set_label('level (dB)'); cb.locator = matplotlib.ticker.MaxNLocator(2); cb.update_ticks()
tun = hb['tuning']['best_floor_percentile']
off = ((seg.t_start - d0) / pd.Timedelta(minutes=1)).astype(int).to_numpy()
Wb = np.stack([Xs[o:o + 15] for o in off]).astype(np.float64); Eb = 10 ** (Wb / 10); ob = np.isfinite(Eb)
qb = np.nanpercentile(np.where(ob, Eb, np.nan), tun, axis=1, keepdims=True)
base_share = np.where(ob, np.clip(Eb - qb, 0, None), 0).sum((1, 2)) / np.maximum(np.where(ob, Eb, 0).sum((1, 2)), 1e-30)
FLOOR = 1e-3
axs[1].step(seg.t_start, np.clip(base_share, FLOOR, 1), where='post', color=GREY, lw=1)
axs[1].step(seg.t_start, np.clip(seg.share, FLOOR, 1), where='post', color=BLUE, lw=1.2)
axs[1].set_yscale('log'); axs[1].set_ylim(FLOOR * .8, 1.5); axs[1].set_yticks([1e-3, 1e-1], ['0.001', '0.1'])
axs[1].yaxis.set_minor_formatter(NullFormatter()); axs[1].set_ylabel('added\nshare')
json.dump(dict(baseline=f'energy above the window floor, {tun}th percentile (tuned on training time)', median_baseline=float(np.median(base_share)),
               median_network=float(seg.share.median()), windows=int(len(seg))), open('results/timeseries_baseline.json', 'w'), indent=1)
axs[2].step(seg.t_start, seg.evidence, where='post', color=GREEN); axs[2].axhline(.5, color='k', ls='--', lw=.7); axs[2].set_ylabel('evidence')
for t_ in seg.t_start[seg.ev]:
    for ax_ in axs: ax_.axvline(t_, color=RED, lw=.6, alpha=.6)
axs[2].set_ylim(0, 1.02); axs[2].set_yticks([.5, 1], ['0.5', '1']); axs[2].xaxis.set_major_formatter(matplotlib.dates.DateFormatter('%d %b %H:%M'))
axs[0].set_title(f"{SS[best.station]['code']} {SS[best.station]['name']}, unit {short_unit(best.recorder)}, held-out time", loc='left')
fig.align_ylabels(axs)
save(fig, 'figures/fig3_timeseries.png')
json.dump(dict(station=best.station, recorder=best.recorder, start=str(d0), end=str(d1), windows=int(len(seg)), detections=int(seg.ev.sum())),
          open('results/timeseries_choice.json', 'w'), indent=1)

# ---------- gallery picks (Fig A5) and the four body cases (Fig 5) ----------
F = pd.read_parquet('results/window_features.parquet')
DD = D.merge(F[['station', 'recorder', 't_start', 'proxy', 'loud_pos'] + [f'x_b{i:02d}' for i in range(25)]], on=['station', 'recorder', 't_start'])
E = DD[DD.ev]; rng = np.random.default_rng(0)
top = E.sort_values('evidence', ascending=False).groupby('station').head(1)
rest = E.drop(top.index); pick = pd.concat([top, rest.loc[rng.choice(rest.index, 12 - len(top), replace=False)]]).sort_values(['station', 't_start'])


def label(r):
    lo_, hi_ = np.nanmean([r[f'x_b{i:02d}'] for i in range(9)]), np.nanmean([r[f'x_b{i:02d}'] for i in range(19, 25)])
    labs = []
    if '12000' in r.recorder: labs.append('12 kHz unit, top bands blanked')
    if r.n_obs < 10: labs.append(f'{r.n_obs} of 15 minutes observed')
    labs.append('rise in high bands' if hi_ > lo_ + 3 else 'rise in low bands' if lo_ > hi_ + 3 else 'rise across bands')
    if r.loud_pos >= 13 or r.loud_pos <= 1: labs.append('peak at window edge')
    labs.append('model-free rise' if r.proxy else 'no model-free rise')
    return labs[:2]


wins = {}
for gr in iter_recorders(a.data, stations=set(pick.station)):
    p = pick[(pick.station == gr['station']) & (pick.recorder == gr['recorder'])]
    if p.empty: continue
    keep = window_keep(gr['X'], gr['bad']); ts = gr['t0'] + pd.to_timedelta(keep, unit='min')
    pos = pd.Series(np.arange(len(ts)), index=ts)
    for i, w_ in zip(p.index, blank_above_nyquist(stack(gr['X'], keep[pos.loc[p.t_start].to_numpy()]), gr['recorder'])): wins[i] = w_
FR = {i: cells(wins[i]) for i in pick.index}
LV = np.nanpercentile(np.concatenate([w.ravel() for w in wins.values()]), [2, 98])   # one level range for Figures 6 and A2


def pair(ax0, ax1, i, title):
    r = pick.loc[i]
    im0 = ax0.imshow(wins[i].T, origin='lower', aspect='auto', cmap='magma', vmin=LV[0], vmax=LV[1]); im1 = ax1.imshow(FR[i].T, origin='lower', aspect='auto', cmap=SEA, vmin=0, vmax=1)
    ax0.set_title(title, loc='left', fontsize=9, fontweight='normal')
    for ax_ in (ax0, ax1): ax_.set_xticks([0, 7, 14], ['0', '7', '14'])
    ax0.set_yticks([0, 24], ['32', '7.9k']); ax1.set_yticks([]); ax0.set_ylabel('band (Hz)')
    return im0, im1


def gallery(idx, titles, path, rows, rh=1.45, hs=1.25, gap=.62, cbx=.9):
    fig, axs5 = plt.subplots(rows, 5, figsize=(W, rh * rows), gridspec_kw=dict(hspace=hs, wspace=.2, width_ratios=[1, 1, gap, 1, 1], right=.86))
    axs5 = np.atleast_2d(axs5)
    for ax_ in axs5[:, 2]: ax_.set_visible(False)
    axs = axs5[:, [0, 1, 3, 4]]
    for j, (i, t) in enumerate(zip(idx, titles)):
        im0, im1 = pair(axs[j // 2, (j % 2) * 2], axs[j // 2, (j % 2) * 2 + 1], i, t)
    for ax_ in axs[-1]: ax_.set_xlabel('minute')
    c0 = fig.add_axes([cbx, .56, .012, .3]); c1 = fig.add_axes([cbx, .14, .012, .3])
    fig.colorbar(im0, cax=c0).set_label('level (dB)'); fig.colorbar(im1, cax=c1).set_label('ship fraction\nper cell')
    save(fig, path)


ttl = lambda j, i: (f"{chr(97 + j)}) {int(pick.loc[i].station[:2])} {SS[pick.loc[i].station]['name']}, {pick.loc[i].t_start:%Y-%m-%d}\n"
                    f"evidence {pick.loc[i].evidence:.2f}, share {pick.loc[i].share:.3f}")          # two lines; rule labels go to the caption

# four body cases, chosen by rule from the gallery
weak = pick.evidence.idxmin()
miss = pick.index[pick.n_obs < 10][0]
fail = pick.index[pick.recorder.str.contains('12000')][0]
interf = [i for i in pick.index if 'rise in low bands' in label(pick.loc[i]) and i not in (weak, miss, fail)][0]
cases = [(weak, 'weak'), (interf, 'interference?'), (miss, 'missing data'), (fail, 'failure')]
RULE = {weak: 'Figure A1a: lowest evidence', interf: 'Figure A1b: first with a rise only in low bands (not A1a, A1c, A1d)',
        miss: 'Figure A1c: first with fewer than 10 observed minutes', fail: 'Figure A1d: first from the 12 kHz unit'}
pick.assign(label=[label(pick.loc[i]) for i in pick.index], chosen_by=[RULE.get(i, '') for i in pick.index])[
    ['station', 'recorder', 't_start', 'evidence', 'share', 'n_obs', 'label', 'chosen_by']].to_csv('results/gallery.csv', index=False)
gallery([i for i, _ in cases], [f"{chr(97 + j)}) {n}: {int(pick.loc[i].station[:2])} {SS[pick.loc[i].station]['name']}\nevidence {pick.loc[i].evidence:.2f}, share {pick.loc[i].share:.3f}"
                                for j, (i, n) in enumerate(cases)], 'figures/fig5_cases.png', 2, rh=.92, hs=1.6, cbx=.915)
six = [i for i in top.sort_values('station').index if i not in [c_ for c_, _ in cases]][:6]
gallery(six, [ttl(j, i) for j, i in enumerate(six)], 'figures/figA2_gallery.png', 3, rh=1.3, hs=1.25, gap=.95, cbx=.925)
json.dump(dict(cases={chr(97 + j): label(pick.loc[i]) for j, (i, _) in enumerate(cases)},
               gallery={chr(97 + j): label(pick.loc[i]) for j, i in enumerate(six)}), open('results/gallery_panels.json', 'w'), indent=1)
json.dump({n: dict(gallery_panel=chr(97 + list(pick.index).index(i)), station=pick.loc[i].station, recorder=pick.loc[i].recorder, t_start=str(pick.loc[i].t_start)) for i, n in cases},
          open('results/cases_choice.json', 'w'), indent=1)

# ---------- Fig 4: map of held-out detections, a Cape Town zoom, and per-station panels (b, c, d share one station axis) ----------
coast = [np.array(l) for l in json.load(open(os.path.join(os.path.dirname(__file__), '..', 'wu', 'coast_sa_natural_earth_10m.json')))]
MK = {'continuous': 'o', '13 on / 47 off': 'D'}; mk = lambda g_: MK.get(g_, 's' if g_.startswith('5 on') else '^')
INSET = (24.75, 26.5, -34.36, -33.65); INSIDE = lambda v: INSET[0] <= v['lon'] <= INSET[1] and INSET[2] <= v['lat'] <= INSET[3]
CAPE = (17.6, 19.1, -34.45, -32.6); IN_CAPE = lambda v: CAPE[0] <= v['lon'] <= CAPE[1] and CAPE[2] <= v['lat'] <= CAPE[3]


def base(ax, lim, labels=True, frame=False):
    for l in coast: ax.plot(l[:, 0], l[:, 1], color='#5b6770', lw=.6)
    ax.set_xlim(lim[0], lim[1]); ax.set_ylim(lim[2], lim[3]); ax.set_aspect(1 / np.cos(np.deg2rad(31)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, p: f'{abs(v):.0f}°S' if labels else ''))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, p: f'{v:.0f}°E' if labels else ''))
    if frame:
        ax.set_facecolor('white'); ax.patch.set_alpha(1)
        for sp in ax.spines.values(): sp.set_visible(True)


LABELS = {}


def draw(ax, f, cmap, vmin, vmax, whisk=None, inset=False, off=.5):
    sc = None
    for v in SS.values():
        if not inset and INSIDE(v): continue
        val = f(v); kw = dict(marker=mk(v['schedule_group']), s=55 if inset else 45, edgecolor='k', linewidth=.7, zorder=3)
        if val is not None and np.isfinite(val): sc = ax.scatter(v['lon'], v['lat'], c=[val], cmap=cmap, vmin=vmin, vmax=vmax, **kw)
        else: ax.scatter(v['lon'], v['lat'], facecolor='white', **kw)
        if v['lat_alt']: ax.scatter(v['lon_alt'], v['lat_alt'], marker='x', color='k', s=14, zorder=3)
        LABELS.setdefault(ax, []).append((str(v['code']), v['lon'], v['lat']))
        d = v['detections_held_out']
        if whisk and d and d['ci95']:
            x_ = v['lon'] + off
            ax.plot([x_, x_], [v['lat'] + (d['ci95'][0] - d['per_obs_hour']) * whisk, v['lat'] + (d['ci95'][1] - d['per_obs_hour']) * whisk], color='k', lw=1.2)
    return sc


PM = J('pressure_map.json'); PS = PM['stations']
# Clustered stations are drawn offshore ("callouts") with a thin line to their true position, identically in a), b) and c).
CALL = {13: (15.2, -31.9), 10: (15.2, -33.5), 9: (15.2, -35.1),
        7: (21.6, -35.9), 3: (23.8, -35.9), 5: (26.0, -35.9), 6: (28.2, -35.9), 4: (30.4, -35.9)}
FRAME = (13.2, 33.6, -36.9, -27.9)
CMAPS = dict(total=LinearSegmentedColormap.from_list('tot', ['#fbf3e6', '#e7b26f', '#b5651d', '#5e3010']),
             net=SEA, rule=LinearSegmentedColormap.from_list('rule', ['#f3f1f7', '#b7a9d1', '#6a51a3', '#3a2369']))
KEYS = dict(total='total_sound_l50_minus_l90_db', net='net_share_mean', rule='energy_rule_share_mean')
CIK = dict(total='total_sound_ci95', net='net_share_ci95', rule='energy_rule_share_ci95')
RANGE = dict(total=(4, 13), net=(0, .0014), rule=(0, .4))
WSC = dict(total=1.0 / 5, net=1.4 / .001, rule=1.4 / .1)                              # whisker: degrees of latitude per unit of value
for k_, (lo_, hi_) in RANGE.items():
    vv = [v[KEYS[k_]] for v in PS.values()]; assert lo_ <= min(vv) and max(vv) <= hi_, (k_, min(vv), max(vv))
fig = plt.figure(figsize=(W, 6.2))
gtop = fig.add_gridspec(1, 3, left=.0, right=1, top=.975, bottom=.662, wspace=.04)
gbot = fig.add_gridspec(1, 2, left=.17, right=.97, top=.552, bottom=.415, width_ratios=[1, 1.25], wspace=.5)
gmon = fig.add_gridspec(2, 1, left=.1, right=.86, top=.25, bottom=-.065, hspace=.1)
NUMPOS = {13: (-.75, 0, 'right'), 10: (-.75, 0, 'right'), 9: (-.75, 0, 'right'), 1: (1.05, -.35, 'left'), 2: (-.8, .2, 'right')}
for j, (k_, title, clab) in enumerate((('total', 'a) Shipping-band sound', 'L50 − L90 excess, 63/125 Hz (dB)'), ('net', 'b) Network', 'mean added share (×10⁻³)'),
                                       ('rule', 'c) Energy rule', 'mean share'))):
    ax = fig.add_subplot(gtop[0, j]); base(ax, FRAME, labels=False); ax.set_xticks([]); ax.set_yticks([])
    for sp_ in ax.spines.values(): sp_.set_visible(False)
    for st_, v in SS.items():
        x_, y_ = CALL.get(v['code'], (v['lon'], v['lat'])); pv = PS.get(st_)
        if v['code'] in CALL: ax.plot([x_, v['lon']], [y_, v['lat']], color=GREY, lw=.5, zorder=1)
        kw = dict(marker=mk(v['schedule_group']), s=46, edgecolor='k', linewidth=.6, zorder=3)
        if pv: sc = ax.scatter(x_, y_, c=[pv[KEYS[k_]]], cmap=CMAPS[k_], vmin=RANGE[k_][0], vmax=RANGE[k_][1], **kw)
        else: ax.scatter(x_, y_, facecolor='white', **kw)
        if pv and k_ in CIK and pv[CIK[k_]]:
            lo_, hi_ = pv[CIK[k_]]; m_ = pv[KEYS[k_]]
            ax.plot([x_ + .62] * 2, [y_ + (lo_ - m_) * WSC[k_], y_ + (hi_ - m_) * WSC[k_]], color='k', lw=1.6, solid_capstyle='butt')
        if True:                                                             # station numbers on every panel
            dx, dy, ha = NUMPOS.get(v['code'], (0, -.9, 'center'))
            ax.text(x_ + dx, y_ + dy, str(v['code']), ha=ha, va='center' if dy > -.5 else 'top', fontsize=9)
    ax.plot([18.4, 18.4], [-30.9, -30.9 + 1.4 * (1 if k_ != 'total' else 1 / 1.4)], color='k', lw=1.6, solid_capstyle='butt')
    ax.text(18.8, -30.3, {'total': '95% bar: 5 dB', 'net': '95% bar: 0.001', 'rule': '95% bar: 0.1'}[k_], va='center', fontsize=9)
    km = 200 / (111 * np.cos(np.deg2rad(31))); ax.plot([30.0, 30.0 + km], [-33.3, -33.3], color='k', lw=2, solid_capstyle='butt')   # scale bar on every panel
    ax.text(30.0 + km / 2, -33.8, '200 km', ha='center', va='top', fontsize=9)
    cax = ax.inset_axes([.12, -.24, .76, .055]); cb = fig.colorbar(sc, cax=cax, orientation='horizontal')
    cb.set_ticks(dict(total=[4, 8, 12], net=[0, .0005, .001], rule=[0, .2, .4])[k_])
    cb.set_ticklabels(dict(total=['4', '8', '12'], net=['0', '0.5', '1'], rule=['0', '0.2', '0.4'])[k_]); cb.set_label(clab)
    ax.set_title(title, loc='left')
    if j == 0:
        ax.annotate('N', xy=(24.0, -31.3), xytext=(24.0, -33.1), ha='center', va='center', fontsize=9.5,
                    arrowprops=dict(arrowstyle='-|>', color='k', lw=1))
# d, e) independent check against AIS vessel presence (Global Fishing Watch; PREREG_GFW.md; results/gfw_validation.json)
GF = J('gfw_validation.json'); CF_, PH_ = GF['confirmatory'], GF['post_hoc']
axg = fig.add_subplot(gbot[0])
rows_ = [('H1', 'H1_A1_vs_P1_box10', 'Pb_H1_A1_vs_P1_mvbox10_moving_vessels', 'shipping band'),
         ('H2', 'H2_A2_vs_P1_box10', 'Pb_H2_A2_vs_P1_mvbox10_moving_vessels', 'detections'),
         ('H3', 'H3_A3_vs_P1_box10', 'Pb_H3_A3_vs_P1_mvbox10_moving_vessels', 'energy rule')]
for yi, (_, kc, kp, lab_) in enumerate(rows_):
    for k_, dy, fc in ((kc, .14, BLUE), (kp, -.14, 'white')):
        r_ = (CF_ if k_ == kc else PH_)[k_]
        axg.plot(r_['ci95'], [yi + dy] * 2, color=BLUE, lw=1.2)
        axg.plot([r_['rho']], [yi + dy], marker='o', mfc=fc, mec=BLUE, mew=1.3, ms=5.5, ls='none',
                 label=None if yi else ('all vessels' if fc == BLUE else 'moving (post hoc)'))
axg.plot([0, 0], [-.5, 2.5], color=GREY, lw=.7); axg.set_yticks(range(3), [r_[3] for r_ in rows_]); axg.set_ylim(2.5, -.5)
axg.set_xlim(-.2, .3); axg.set_xticks([-.1, 0, .1, .2]); axg.set_xticklabels(['−0.1', '0', '0.1', '0.2'])
axg.set_xlabel('daily ρ with AIS vessels\n(10-km box, within recorder)'); axg.set_title('d) Daily: follows AIS?', loc='left')
axl = fig.add_subplot(gbot[1]); E1 = GF['exploratory']['E1_summary']['pooled']; LG = np.arange(-12, 13)
ci_ = np.array([E1['dw25']['rho_by_lag_ci95'][str(l)] for l in LG])
axl.fill_between(LG, ci_[:, 0], ci_[:, 1], color=BLUE, alpha=.18, lw=0)
axl.plot(LG, [E1['dw25']['rho_by_lag'][str(l)] for l in LG], color=BLUE, lw=1.6, marker='o', ms=0, label='all vessels')
axl.plot(LG, [E1['mvdw25']['rho_by_lag'][str(l)] for l in LG], color=GREEN, lw=1.6, ls='--', label='moving (post hoc)')
axl.axhline(0, color=GREY, lw=.7); axl.axvline(2, color=ORANGE, lw=1, ls=':', ymax=.9)
axl.text(2.6, .16, 'UTC+2', color=ORANGE, fontsize=9, va='center', ha='left')
axl.set_xticks([-12, -6, 0, 6, 12]); axl.set_xlim(-12, 12); axl.set_ylim(-.03, .2); axl.set_yticks([0, .1])
axl.set_xlabel('recorder clock − UTC (h)'); axl.set_ylabel('hourly ρ'); axl.set_title('e) Hourly: 63 + 125 Hz sound', loc='left')

fig.text(.97, .318, 'Powered by Global Fishing Watch', ha='right', va='top', fontsize=9, color='#444444')
# f) time dimension: held-out detection rate by station and month (white: no recording; grey: recorded, no held-out time)
Dm_ = D.assign(month=D.t_start.dt.to_period('M'))
am_ = Dm_.groupby(['station', 'month']).size().rename('n').reset_index()
hm_ = Dm_[Dm_.held_out].groupby(['station', 'month']).agg(det=('ev', 'sum'), om=('n_obs', 'sum')).reset_index()
mm_ = am_.merge(hm_, on=['station', 'month'], how='left'); mm_['r'] = mm_.det / (mm_.om / 60)
mo_ = pd.period_range(Dm_.month.min(), Dm_.month.max(), freq='M'); st_ = sorted(SS, key=lambda k: SS[k]['code'])
Gm = np.full((len(st_), len(mo_)), np.nan); Gg = np.full_like(Gm, np.nan); mi_ = {m: i for i, m in enumerate(mo_)}
for r_ in mm_.itertuples():
    if np.isfinite(r_.r): Gm[st_.index(r_.station), mi_[r_.month]] = r_.r
    else: Gg[st_.index(r_.station), mi_[r_.month]] = 1
# f, top) shipping-band sound by station and month (results/band_by_month.csv, scripts/37_band_by_month.py; held-out minutes)
BM = pd.read_csv('results/band_by_month.csv'); BM = BM[BM.level == 'station']
Gb = np.full((len(st_), len(mo_)), np.nan)
for r_ in BM.itertuples():
    p_ = pd.Period(r_.month, freq='M')
    if p_ in mi_ and np.isfinite(r_.l50_minus_l90_db): Gb[st_.index(r_.station), mi_[p_]] = r_.l50_minus_l90_db
axb = fig.add_subplot(gmon[0])
imb = axb.imshow(Gb, aspect='auto', cmap=CMAPS['total'], vmin=RANGE['total'][0], vmax=RANGE['total'][1], interpolation='none')
axb.set_xticks(yr_ if 'yr_' in dir() else [], []); axb.set_yticks(range(0, len(st_), 2), [str(SS[k]['code']) for k in st_[::2]])
axbr = axb.twinx(); axbr.set_ylim(axb.get_ylim()); axbr.set_yticks(range(1, len(st_), 2), [str(SS[k]['code']) for k in st_[1::2]])
axb.set_title('f) Over time: shipping-band sound (top) and held-out detections (bottom)', loc='left')
for sp_ in axb.spines.values(): sp_.set_visible(True)
cbb = fig.colorbar(imb, cax=axb.inset_axes([1.06, 0, .015, 1]), ticks=[6, 12]); cbb.set_label('L50 − L90\n(dB)')
axf = fig.add_subplot(gmon[1])
axf.imshow(Gg, aspect='auto', cmap=matplotlib.colors.ListedColormap(['#d9d9d9']), interpolation='none')
imf = axf.imshow(Gm, aspect='auto', cmap=SEA, vmin=0, vmax=.08, interpolation='none')
yr_ = [i for i, m in enumerate(mo_) if m.month == 1]
axf.set_xticks(yr_, [str(mo_[i].year) for i in yr_]); axf.set_yticks(range(0, len(st_), 2), [str(SS[k]['code']) for k in st_[::2]])
axr_ = axf.twinx(); axr_.set_ylim(axf.get_ylim()); axr_.set_yticks(range(1, len(st_), 2), [str(SS[k]['code']) for k in st_[1::2]])
axf.set_ylabel('station'); axb.set_ylabel('station')
yr_ = [i for i, m in enumerate(mo_) if m.month == 1]; axb.set_xticks(yr_, [''] * len(yr_))
for sp_ in axf.spines.values(): sp_.set_visible(True)
cbf = fig.colorbar(imf, cax=axf.inset_axes([1.06, 0, .015, 1]), ticks=[0, .04, .08]); cbf.set_label('per observed\nhour')
save(fig, 'figures/fig4_maps.png')
# Figure A3: where and when it fires (held-out detection rate by schedule, and by station and month)
fig = plt.figure(figsize=(W, 1.75))                      # held-out detection rate by schedule (results only; not in the PDF)
gsp = fig.add_gridspec(1, 1, left=.17, right=.9, top=.86, bottom=.3)
# c) per station, grouped by schedule; rows under the axis give each station's total sound and model-free rises
order, groups = [], {}
for k, v in SS.items(): groups.setdefault(v['schedule_group'], []).append(v)
xx, spans = 0, []
for gi, (gname, items) in enumerate(sorted(groups.items(), key=lambda t: -len(t[1]))):
    start = xx
    for v in sorted(items, key=lambda t: t['code']): order.append((xx, v, gname)); xx += 1
    spans.append((start - .45, xx - .55, gname, gi)); xx += 1.0
axd = fig.add_subplot(gsp[0])
YB = -.016                                                              # open markers sit above the axis line
for x0_, v, g_ in order:
    d = v['detections_held_out']
    if d is None:
        up = v['detections'].get('poisson_upper95')
        if up: axd.annotate('', (x0_, up), (x0_, .006), arrowprops=dict(arrowstyle='->', color=GREY, shrinkA=0, shrinkB=0, lw=1.2), zorder=2)
        axd.scatter(x0_, 0, marker=mk(g_), facecolor='white', edgecolor='k', s=40, zorder=5)
    else:
        axd.scatter(x0_, d['per_obs_hour'], marker=mk(g_), color=BLUE, s=45, zorder=3)
        if d['ci95']: axd.vlines(x0_, d['ci95'][0], d['ci95'][1], color=BLUE, lw=1.5)
for lo_, hi_, gname, gi in spans:
    axd.axvspan(lo_, hi_, ymax=.78, color=['#f2f7fb', '#fbf2ea', '#f2fbf4', '#f7f2fb'][gi % 4], zorder=0)
    axd.text((lo_ + hi_) / 2, .91, {'continuous': 'continuous', '13 on / 47 off': '13 min/h'}.get(gname, '5 on/5 off' if gname.startswith('5 on') else 'duty-cycled'),
             ha='center', va='center', fontsize=9, transform=axd.get_xaxis_transform())
axd.set_xticks([o[0] for o in order], [f"{v['code']}\n{(v['detections_held_out'] or {}).get('day_clusters', 0)}\n{v['proxy']['per_obs_hour']:.2f}"
                                       for _, v, _ in order])
axd.set_xlim(order[0][0] - .7, order[-1][0] + .7)
axd.annotate('station\nheld-out days\nrises/h', (0, 0), xycoords='axes fraction', xytext=(-4, -7), textcoords='offset points', ha='right', va='top',
             fontsize=9, linespacing=plt.rcParams.get('text.linespacing', 1.2) if 'text.linespacing' in plt.rcParams else 1.2)
axd.set_ylabel('detections\nper obs. hour'); axd.set_ylim(YB, .17); axd.set_yticks([0, .05, .1]); axd.spines['bottom'].set_position(('data', YB))
axd.set_title('Held-out detections per observed hour, by recording schedule', loc='left')

# d) held-out detection rate by station and month (white: no recordings; grey: recorded, no held-out time)
D['month'] = D.t_start.dt.to_period('M')
allm = D.groupby(['station', 'month']).size().rename('windows_all').reset_index()
hm = D[D.held_out].groupby(['station', 'month']).agg(windows=('ev', 'size'), detections=('ev', 'sum'), obs_min=('n_obs', 'sum')).reset_index()
hm['obs_hours'] = hm.obs_min / 60; hm['per_obs_hour'] = hm.detections / hm.obs_hours
mm = allm.merge(hm, on=['station', 'month'], how='left')
mm.assign(month=mm.month.astype(str)).drop(columns='obs_min').round(4).to_csv('results/station_month_heldout_rates.csv', index=False)
months = pd.period_range(D.month.min(), D.month.max(), freq='M'); sts = sorted(SS, key=lambda k: SS[k]['code'])
G = np.full((len(sts), len(months)), np.nan); Rgrey = np.zeros_like(G)
mi = {m: i for i, m in enumerate(months)}
for r in mm.itertuples():
    i, j = sts.index(r.station), mi[r.month]
    if np.isfinite(r.per_obs_hour): G[i, j] = r.per_obs_hour
    else: Rgrey[i, j] = 1
save(fig, 'figures/fig_schedule_rates.png')
fig = plt.figure(figsize=(W, 1.6)); axm = fig.add_axes([.1, .12, .78, .86])
vmax = .08
axm.imshow(np.where(Rgrey > 0, 1, np.nan), aspect='auto', cmap=matplotlib.colors.ListedColormap(['#d9d9d9']), interpolation='none')
axm.imshow(G, aspect='auto', cmap=SEA, vmin=0, vmax=vmax, interpolation='none')
yr = [i for i, m in enumerate(months) if m.month == 1]
axm.set_xticks(yr, [str(months[i].year) for i in yr]); axm.set_yticks(range(0, len(sts), 2), [str(SS[k]['code']) for k in sts[::2]])
axr = axm.twinx(); axr.set_ylim(axm.get_ylim()); axr.set_yticks(range(1, len(sts), 2), [str(SS[k]['code']) for k in sts[1::2]])   # alternate sides: rows are thin
axm.set_ylabel('station')
for sp_ in axm.spines.values(): sp_.set_visible(True)
cbm = fig.colorbar(axm.images[-1], cax=axm.inset_axes([1.06, 0, .015, 1]), ticks=[0, .04, .08]); cbm.set_label('per observed\nhour')
save(fig, 'figures/figA3_months.png')

# ---------- Fig A1: band evidence ----------
h, mw = J('heldout_B2.json'), J('metric_weighting.json')
eb = J('event_bands.json')
fig, axs = plt.subplots(1, 2, figsize=(W, 1.6), gridspec_kw=dict(wspace=.55))
occ = np.array(h['band_occlusion_mean_abs_change'])
axs[0].bar(range(25), occ, color=BLUE); ax2 = axs[0].twinx(); ax2.plot(range(25), np.array(mw['energy_share_heldout']) * 100, color=ORANGE, marker='.')
ax2.set_ylabel('% of window energy (line)', color=ORANGE); ax2.spines['right'].set_visible(True)
axs[0].set_ylabel('change in share (bars)'); axs[0].set_title('a) Held-out mixtures', loc='left'); axs[0].set_xticks([0, 5, 10, 15, 24], [TL[i] for i in (0, 1, 2, 3, 5)]); axs[0].set_xlabel('band (Hz)')
o = eb['occlusion_real_events']; axs[1].bar(range(25), o['evidence_mean_abs_change'], color=GREEN)
axs[1].set_xticks([0, 5, 10, 15, 24], [TL[i] for i in (0, 1, 2, 3, 5)]); axs[1].set_xlabel('band (Hz)'); axs[1].set_ylabel('change in evidence')
axs[1].set_title(f"b) {o['windows']} real detections", loc='left')
save(fig, 'figures/figA1_bands.png')
if FAILS:
    raise SystemExit(f'{len(FAILS)} text overlaps: fix before building')
print('figures written; overlap check passed on every figure')
