"""Figure for the GFW check (PREREG_GFW.md): figures/fig_gfw.png, 7 in wide, three panels.
a) per-recorder within-recorder Spearman rho of daily peak vessels (10-km box) with H1 shipping-band level, H2 model detections and
   H3 energy rule (day-bootstrap 95% CI; pooled value with station-cluster CI);
b) pooled rho of daily presence with each decidecade band (daily, CI band; hourly at the E1 alignment);
c) pooled hourly cross-correlation of de-seasoned presence (distance-weighted, 25 km) with the 63+125 Hz level vs clock lag.
Text check as in scripts/42_fig_interp.py: nothing below 8 pt at 7 in, no text touching data, other text or spines.
Run by scripts/51_gfw_vs_acoustics.py, or alone: python scripts/gfw_fig.py
"""
import json, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))


def _checker():
    """The text checker of scripts/42_fig_interp.py, without running that script's figure code."""
    src = open(os.path.join(HERE, '42_fig_interp.py')).read()
    head = src.split('fig, (axa, axb) = plt.subplots')[0]
    head = head.replace("LS = json.load(open('results/interp_level_shape.json')); MN = json.load(open('results/interp_minutes.json'))", '')
    ns = {'__file__': os.path.join(HERE, '42_fig_interp.py')}; exec(compile(head, '42_fig_interp_head', 'exec'), ns)
    return ns


def short(rk):
    st, rec = rk.split('|'); name = st[3:].replace('_', ' ').replace('Saldhana', 'Saldanha').replace('St Croix Island', 'St Croix')
    r = rec.rsplit('.', 2)[0]; p = r.replace('.', '_').split('_')
    u = 'SM2M' if r.startswith('SM2M') else (p[-1] if r.startswith('URN.') else p[1]) if r.startswith(('URN', 'ST')) else p[0]
    if rec.startswith('URN.') and name == 'St Croix': u += ' (BI file)' if 'BirdIsland' in rec else ' (SC file)'   # two deployments of unit 6509
    return f'{name} {u}'


def main():
    os.chdir(os.path.join(HERE, '..'))
    ns = _checker(); check = ns['check']; BLUE, ORANGE, GREY = ns['BLUE'], ns['ORANGE'], ns['GREY']; GREEN = '#3a8a4f'
    V = json.load(open('results/gfw_validation.json')); C = V['confirmatory']
    SP = pd.read_csv('results/gfw_band_spectrum.csv'); E1 = V['exploratory']['E1_summary']['pooled']['dw25']
    keys = [('H1_A1_vs_P1_box10', BLUE, 'o', 'H1 shipping-band level'), ('H2_A2_vs_P1_box10', ORANGE, 's', 'H2 model detections'),
            ('H3_A3_vs_P1_box10', GREEN, '^', 'H3 energy rule')]
    recs = [r['recorder'] for r in C[keys[0][0]]['per_recorder'] if r['pooled']]
    fig = plt.figure(figsize=(6.6, 5.6))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.0], height_ratios=[1, 1], wspace=.42, hspace=.95)
    axa = fig.add_subplot(gs[:, 0]); axb = fig.add_subplot(gs[0, 1]); axc = fig.add_subplot(gs[1, 1])
    # ---- a) per recorder
    y0 = np.arange(len(recs))[::-1] + 1.6
    for j, (k, col, mk, lab) in enumerate(keys):
        pr = {r['recorder']: r for r in C[k]['per_recorder']}
        dy = (j - 1) * .24
        for i, rk in enumerate(recs):
            r = pr[rk]
            if r.get('rho') is None: continue
            lo, hi = r.get('ci95_days', [r['rho'], r['rho']])
            axa.plot([lo, hi], [y0[i] + dy] * 2, color=col, lw=1.0, solid_capstyle='butt')
            axa.plot(r['rho'], y0[i] + dy, mk, color=col, ms=4, label=lab if i == 0 else None)
        P = C[k]; axa.plot(P['ci95'], [.2 + dy * 1.4] * 2, color=col, lw=2.2, solid_capstyle='butt')
        axa.plot(P['rho'], .2 + dy * 1.4, mk, color=col, ms=6, mec='black', mew=.6)
    axa.axvline(0, color=GREY, lw=.7); axa.axhline(.95, color=GREY, lw=.5, ls=':')
    axa.set_yticks(list(y0) + [.2], [short(r) for r in recs] + ['pooled'])
    axa.set_ylim(-.45, y0[0] + .6); axa.set_xlim(-.85, .85)
    axa.set_xlabel('Spearman ρ with daily peak vessels\n(10-km box, within recorder)')
    axa.set_title('a) Per recorder', loc='left')
    axa.legend(frameon=False, loc='upper center', bbox_to_anchor=(.35, -.17), ncol=1, handletextpad=.3, borderaxespad=0)
    # ---- b) band spectrum
    f = SP.band_hz.to_numpy()
    axb.fill_between(f, SP.daily_lo_P1_box10, SP.daily_hi_P1_box10, color=BLUE, alpha=.18, lw=0)
    axb.plot(f, SP.daily_rho_P1_box10, '-o', color=BLUE, ms=3, lw=1.2, label='daily, peak vessels')
    if SP.hourly_rho_dw25_at_lag.notna().any():
        axb.plot(f, SP.hourly_rho_dw25_at_lag, '--', color=ORANGE, lw=1.2, label=f'hourly, lag {int(SP.hourly_lag_h.iloc[0]):+d} h')
    axb.axhline(0, color=GREY, lw=.7); axb.set_xscale('log')
    axb.set_xticks([31.6, 100, 316, 1000, 3162], ['32', '100', '316', '1k', '3.2k']); axb.minorticks_off()
    axb.set_xlabel('decidecade band (Hz)'); axb.set_ylabel('pooled ρ')
    axb.set_title('b) Which bands follow traffic', loc='left')
    lo, hi = axb.get_ylim(); axb.set_ylim(min(lo, -.05), hi)
    axb.legend(frameon=False, loc='upper center', bbox_to_anchor=(.5, -.42), ncol=2, handlelength=1.6, columnspacing=1.0, borderaxespad=0)
    # ---- c) clock lag
    L = np.array(sorted(int(k) for k in E1['rho_by_lag'])); r = np.array([E1['rho_by_lag'][str(l)] for l in L])
    ci = np.array([E1['rho_by_lag_ci95'][str(l)] for l in L])
    axc.fill_between(L, ci[:, 0], ci[:, 1], color=BLUE, alpha=.18, lw=0)
    axc.plot(L, r, '-o', color=BLUE, ms=3, lw=1.2)
    MV = V['exploratory']['E1_summary']['pooled'].get('mvdw25')
    if MV:                                                                   # post-hoc: moving vessels only
        axc.plot(L, [MV['rho_by_lag'][str(l)] for l in L], '-s', color=GREEN, ms=2.5, lw=1.0)
    axc.axvline(0, color=GREY, lw=.7, ls=':'); axc.axvline(2, color=ORANGE, lw=.9, ls='--')
    axc.axhline(0, color=GREY, lw=.7)
    axc.set_xticks(range(-12, 13, 4)); axc.set_xlim(-12.5, 12.5)
    axc.set_xlabel('acoustic clock − UTC (h)'); axc.set_ylabel('pooled ρ (hourly)')
    axc.set_title('c) Clock offset', loc='left')
    lo, hi = axc.get_ylim(); axc.set_ylim(lo, hi + (hi - lo) * .05)
    from matplotlib.lines import Line2D
    axc.legend([Line2D([], [], color=BLUE, marker='o', ms=3), Line2D([], [], color=GREEN, marker='s', ms=2.5),
                Line2D([], [], color=ORANGE, ls='--'), Line2D([], [], color=GREY, ls=':')],
               ['all vessels', 'moving vessels', 'UTC+2 (SAST)', 'UTC'],
               frameon=False, loc='upper center', bbox_to_anchor=(.5, -.42), ncol=2, handlelength=1.6, columnspacing=1.0, borderaxespad=0)
    fig.text(.99, -.095, 'AIS vessel presence: Powered by Global Fishing Watch', ha='right', va='top', fontsize=8.5, color='#555555')
    probs = check(fig)
    if probs: raise SystemExit(f'{len(probs)} text problems: fix before saving')
    os.makedirs('figures', exist_ok=True); fig.savefig('figures/fig_gfw.png'); print('wrote figures/fig_gfw.png')


if __name__ == '__main__':
    main()
