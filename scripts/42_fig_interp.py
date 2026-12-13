"""Figure for the interpretability checks (PREREG_INTERP.md): figures/fig_interp.png, 7 in wide, two panels.
a) Level or shape: mean change of the network's share reading under level shifts and spectral tilts (held-out mixtures and
   real detections), with the fraction of real detections that stay detected.
b) Which minutes: mean change of the share when one minute is hidden, by offset from the passage's peak minute (held-out
   single-passage mixtures: total and context part) and from the loudest minute (real detections: context part).
Text is checked before saving: nothing may print below 8 pt at 7 in width or touch data, other text or an axis spine
(same rules as scripts/30_figures.py).
Usage: python scripts/42_fig_interp.py      (reads results/interp_level_shape.json and results/interp_minutes.json)
"""
import json, os
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox
from matplotlib.text import Text
from matplotlib.spines import Spine
import matplotlib.collections as mcoll, matplotlib.lines as mlines, matplotlib.patches as mpatches

os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['DejaVu Serif'], 'font.size': 9, 'axes.titlesize': 9.5,
                     'axes.titleweight': 'bold', 'axes.labelsize': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'legend.fontsize': 8.5, 'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5, 'savefig.dpi': 300,
                     'savefig.bbox': 'tight'})
BLUE, ORANGE, GREY = '#1f5f8b', '#e07b24', '#8a96a3'          # the paper's colours (scripts/30_figures.py)
LS = json.load(open('results/interp_level_shape.json')); MN = json.load(open('results/interp_minutes.json'))
WIDTH, MIN_PT = 7.0, 8.0


# ---------- text check (subset of scripts/30_figures.py's rule, printed at 7 in) ----------
def _texts(fig, r):
    out = []
    for i, ax in enumerate(fig.axes):
        items = [ax.title, ax._left_title, ax._right_title, ax.xaxis.label, ax.yaxis.label] + list(ax.texts)
        for axis in (ax.xaxis, ax.yaxis):
            for tk in axis._update_ticks():
                if tk.get_visible(): items += [tk.label1, tk.label2]
        for t in items:
            if t.get_visible() and t.get_text().strip(): out.append((f'axes{i} "{t.get_text()[:20]}"', t, Text.get_window_extent(t, r).padded(2), [t.get_fontsize()]))
        lg = ax.get_legend()
        if lg is not None: out.append((f'axes{i} legend', lg, lg.get_window_extent(r).padded(2), [x.get_fontsize() for x in lg.get_texts()]))
    for t in fig.texts:
        if t.get_text().strip(): out.append((f'figure "{t.get_text()[:20]}"', t, Text.get_window_extent(t, r).padded(2), [t.get_fontsize()]))
    for lg in fig.legends: out.append(('figure legend', lg, lg.get_window_extent(r).padded(2), [x.get_fontsize() for x in lg.get_texts()]))
    return out


def _hit(c, bb):
    if c.get_clip_on() and c.get_clip_box() is not None:
        bb = Bbox.intersection(bb, c.get_clip_box())
        if bb is None: return False
    if isinstance(c, mlines.Line2D):
        tp = c.get_transform().transform_path(c.get_path())
        if c.get_linestyle() not in ('None', '', ' ') and c.get_linewidth() > 0 and len(tp.vertices) > 1 and tp.intersects_bbox(bb, filled=False): return True
        if c.get_marker() not in ('None', '', ' ', None):
            xy = tp.vertices; rad = c.get_markersize() * c.figure.dpi / 72 / 2
            return bool(((xy[:, 0] + rad >= bb.x0) & (xy[:, 0] - rad <= bb.x1) & (xy[:, 1] + rad >= bb.y0) & (xy[:, 1] - rad <= bb.y1)).any())
        return False
    if isinstance(c, (mcoll.LineCollection, mcoll.PolyCollection)):
        filled = not isinstance(c, mcoll.LineCollection)
        return any(c.get_transform().transform_path(p).intersects_bbox(bb, filled=filled) for p in c.get_paths())
    if isinstance(c, Spine) or isinstance(c, mpatches.Patch):
        return c.get_transform().transform_path(c.get_path()).intersects_bbox(bb, filled=isinstance(c, mpatches.Rectangle) and c.get_fill())
    return False


def check(fig):
    fig.canvas.draw(); r = fig.canvas.get_renderer(); T = _texts(fig, r); probs = []
    data = []
    for i, ax in enumerate(fig.axes):
        for c in ax.get_children():
            if c is ax.patch or not c.get_visible(): continue
            if isinstance(c, (mlines.Line2D, mcoll.Collection)) or (isinstance(c, mpatches.Patch) and not isinstance(c, Spine)): data.append((f'axes{i} {type(c).__name__}', c))
        for nm, sp in ax.spines.items():
            if sp.get_visible(): data.append((f'axes{i} spine {nm}', sp))
    for j, (n1, t1, b1, _) in enumerate(T):
        for n2, _, b2, _ in T[j + 1:]:
            if Bbox.intersection(b1, b2) is not None: probs.append(f'{n1} x {n2}')
        for n2, c in data:
            if _hit(c, b1): probs.append(f'{n1} x {n2}')
    scale = WIDTH / fig.get_tightbbox(r).width
    for n1, _, _, sizes in T:
        if min(sizes) * scale < MIN_PT - 1e-6: probs.append(f'{n1} prints at {min(sizes) * scale:.1f} pt')
    for p in probs: print('  PROBLEM', p)
    print(f'  check: {len(T)} text items, {len(data)} data artists/spines, printed at {scale:.2f}x, {len(probs)} problems')
    return probs


fig, (axa, axb) = plt.subplots(1, 2, figsize=(WIDTH, 3.2), gridspec_kw=dict(width_ratios=[1.05, 1], wspace=.32))

# ---------- a) level or shape ----------
conds = ['-12 dB', '-6 dB', '+6 dB', '+12 dB', '-6 dB/dec', '-3 dB/dec', '+3 dB/dec', '+6 dB/dec']
xl = ['−12', '−6', '+6', '+12', '−6', '−3', '+3', '+6']
x = np.array([0, 1, 2, 3, 4.8, 5.8, 6.8, 7.8])
for key, col, mk, lab, dx in (('heldout_val_B2', BLUE, 'o', 'held-out mixtures', -.13), ('real_detections', ORANGE, 's', 'real detections', .13)):
    v = np.array([LS[key]['conditions'][c]['abs_net'] for c in conds])
    axa.errorbar(x + dx, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt=mk, color=col, ms=5, lw=1.2, capsize=0, label=lab)
axa.set_yscale('log')
axa.set_xticks(x, xl); axa.set_xlim(-.6, 8.4)
axa.set_ylabel('mean |change of share reading|')
axa.set_title('a) Level or spectral shape?', loc='left')
axa.set_ylim(2e-4, 0.25)
sd = [LS['real_detections']['conditions'][c]['still_detected'][0] for c in conds]
for xi, v in zip(x, sd):                                     # % of real detections that stay detected
    axa.text(xi, .93, f'{100 * v:.0f}', transform=axa.get_xaxis_transform(), ha='center', va='center', color='#333333')
axa.text(3.9, .81, '% of real detections still detected', transform=axa.get_xaxis_transform(), ha='center', va='center',
         color='#555555', fontsize=8.5)
axa.text(1.5, -.17, 'level (dB)', transform=axa.get_xaxis_transform(), ha='center', va='top')
axa.text(6.3, -.17, 'tilt (dB/decade)', transform=axa.get_xaxis_transform(), ha='center', va='top')
axa.axvline(3.9, color=GREY, lw=.6, ls=':', ymax=.72)
axa.legend(frameon=False, loc='upper center', bbox_to_anchor=(.5, -.29), ncol=2, handletextpad=.3, columnspacing=1.2)

# ---------- b) which minutes ----------
S = MN['single_passage_heldout']['by_offset_from_peak']; R = MN['real_detections']['by_offset_from_loudest']
offs = list(range(-7, 8))
for src, key, col, mk, ls, lab, mfc in ((S, 'abs_d_share', BLUE, 'o', '-', 'held-out: total', BLUE),
                                        (S, 'abs_d_ctx', BLUE, 'o', '--', 'held-out: context', 'white'),
                                        (R, 'abs_d_ctx', ORANGE, 's', '-', 'real: context', ORANGE)):
    v = np.array([src[str(o)][key] for o in offs])
    axb.fill_between(offs, v[:, 1], v[:, 2], color=col, alpha=.15, lw=0)
    axb.plot(offs, v[:, 0], ls=ls, marker=mk, color=col, mfc=mfc, ms=4.5, lw=1.3, label=lab)
axb.set_yscale('log')
axb.set_xticks(range(-6, 7, 2)); axb.set_xlim(-7.5, 7.5)
axb.set_xlabel('hidden minute − peak minute (real: loudest minute)')
axb.set_ylabel('mean |change of share|')
axb.set_title('b) Which minutes drive the estimate?', loc='left')
lo, hi = axb.get_ylim(); axb.set_ylim(lo, hi * 1.6)
axb.legend(frameon=False, loc='upper center', bbox_to_anchor=(.5, -.29), ncol=2, handletextpad=.3, columnspacing=1.2, handlelength=1.8)

probs = check(fig)
if probs: raise SystemExit(f'{len(probs)} text problems: fix before saving')
os.makedirs('figures', exist_ok=True); fig.savefig('figures/fig_interp.png'); print('wrote figures/fig_interp.png')
