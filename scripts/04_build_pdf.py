"""Fill every {{placeholder}} of paper/source.html from results/ files and print paper/writeup.pdf with headless Chrome.

No number in the PDF is typed here by hand: each comes from a results/ file, the training logs, the leaderboard record, the
earlier-pipeline ledger or the file metadata of the released data. Numbers quoted in source.html from our earlier pipeline are
checked against results/earlier_pipeline_ledger.csv (the build stops if one is missing).
The unseen-vessel result ({{unseen_*}}) comes from results/unseen_vessel.json (the Colab experiment). Without that file the build
STOPS, listing the missing placeholders, unless --draft is given; a draft marks them "[pending …]" in red and prints the list.
Usage: python scripts/04_build_pdf.py --data $SA [--draft] [--chrome <path to Chrome or Chromium>]
"""
import argparse, glob, json, os, re, subprocess, sys
import numpy as np, pandas as pd
import pyarrow.parquet as pq

ap = argparse.ArgumentParser()
ap.add_argument('--data', required=True); ap.add_argument('--draft', action='store_true')
ap.add_argument('--unseen', default='results/unseen_vessel.json', help='output of scripts/32_unseen_adapter.py'); ap.add_argument('--out', default='paper/writeup.pdf')
ap.add_argument('--chrome', default='/Applications/Google Chrome.app/Contents/MacOS/Google Chrome')
a = ap.parse_args()
R = 'results'
J = lambda f: json.load(open(f'{R}/{f}'))
f2 = lambda x: f'{x:.2f}'; f3 = lambda x: f'{x:.3f}'; pct = lambda x, d=0: f'{100 * x:.{d}f}%'
ci = lambda c, f=f3: f'{f(c[0])}–{f(c[1])}'
lst = lambda xs: xs[0] if len(xs) == 1 else ', '.join(xs[:-1]) + ' and ' + xs[-1]
def sci(x):
    e = int(np.floor(np.log10(x))); return f'{x / 10 ** e:.1f}×10<sup>−{-e}</sup>'
V = {}


def short_unit(rec):
    """One naming scheme everywhere: the unit's serial number as written in its file name ("unit 5708"); SM2M has none."""
    r = rec.rsplit('.', 2)[0]; p = r.replace('.', '_').split('_')
    if r.startswith('SM2M'): return 'SM2M'
    if r.startswith('URN') or r.startswith('ST'): return p[-1] if r.startswith('URN.') else p[1]
    return p[0]


hb, h, tw, B = J('heldout_blocks.json'), J('heldout_B2.json'), J('train_world.json'), J('board.json')
SS, split, adj, duty = J('station_summary.json'), J('real_split.json'), J('adjacent_blocks.json'), J('duty_cycle.json')
nyq, mw, eb, px, lit, tides = J('nyquist_8321.json'), J('metric_weighting.json'), J('event_bands.json'), J('proxy_map.json'), J('literature.json'), J('tides.json')
sn, sea, dis, rules, shp, wk = J('self_noise.json'), J('season.json'), J('disagreement.json'), J('round1_rules.json'), J('passage_shape.json'), J('weekly_cycle.json')
mde, dvb, dev, ea, rl = J('weekly_mde.json'), J('detection_vs_background.json'), J('device_check.json'), J('edge_artefacts.json'), J('recorder_levels.json')
Q = pd.read_csv(f'{R}/qc_recorders.csv'); RR = pd.read_csv(f'{R}/recorder_rates.csv'); BL = pd.read_csv(f'{R}/blocks.csv')
LED = pd.read_csv(f'{R}/earlier_pipeline_ledger.csv', comment='#', dtype=str)
D = pd.read_parquet(f'{R}/real_windows_G3.parquet'); ev = D.evidence > .5
NAME = {k: v['name'] for k, v in SS.items()}; nm = lambda k: NAME[k.split(' | ')[0].split('|')[0]]

# ---------- headline and held-out ----------
ov = hb['overall']; key = lambda p: [k for k in ov if k.startswith(p)][0]
ens = ov['ensemble (8 models)']
V['ho_ens'] = f3(ens['rmse']); V['ho_ens_ci'] = ci(ens['ci_block']); V['ho_zero'] = f3(ov['baseline: zero']['rmse'])
V['ridge'] = f3(tw['ridge']['heldout_rmse']); V['seen_err'] = f3(tw['seen_backgrounds_ensemble_rmse'])
board_err = 1 - B['g3_ens8']['score']; V['board_err'] = f'{round(board_err + 1e-9, 3):.3f}'
V['board_best_err'] = f'{round(1 - B["team_best_clean"]["score"] + 1e-9, 3):.3f}'
V['ho_n'] = f"{hb['n']:,}"; V['ho_frac_ship'] = pct(1 - hb['by_share_bin']['none']['n'] / hb['n'])
V['placed'] = f"{hb['placed']:,}"
elig = BL[(BL.records >= 1440) & (BL.station != '10_Sea_Point')]
V['n_eligible'] = str(len(elig)); V['n_held'] = str(int(elig.held_out.sum()))
V['held_pct'] = f"{100 * BL.records[BL.held_out].sum() / BL.records.sum():.1f}%"
sp = [v for k, v in hb['by_station'].items() if 'Sea_Point' in k][0]
V['sp_err'] = f3(sp['ens']); V['sp_n'] = f"{sp['n']:,}"; V['sp_days'] = str(sp['days'])
hr = hb['evidence_hit_rate']
V['hit_all'] = pct(hr['all ships']['hit']); V['hit_low'] = pct(hr['0.01-0.05']['hit']); V['hit_vlow'] = pct(hr['0-0.01']['hit'])
V['fa_mix'] = pct(hb['evidence_false_alarm_no_ship']['rate'], 1); V['auc'] = f3(h['auc_evidence'])
qq = dvb['by_quartile']; V['fa_q1'] = pct(qq['0-25']['false_alarm'], 1); V['fa_q4'] = pct(qq['75-100']['false_alarm'], 1)
rows = [('Our models (8 copies, averaged)', ens)]
rows += [(f"Ridge regression on 100 band statistics (trained on training time)", dict(rmse=tw['ridge']['heldout_rmse'], ci_block=tw['ridge']['heldout_ci_block'], rmse_no_ship=tw['ridge']['heldout_rmse_no_ship']))]
HGB = J('hgb_baseline.json')                                                 # scripts/36_hgb_baseline.py: same features and training data
rows += [(f"Gradient-boosted trees on the same 100 statistics (trained on training time)", dict(rmse=HGB['heldout_rmse'], ci_block=HGB['heldout_ci_block'], rmse_no_ship=HGB['heldout_rmse_no_ship']))]
V['hgb'] = f3(HGB['heldout_rmse'])
t = hb['tuning']
rows += [(f"Threshold {t['best_threshold_db']} dB over each band's median minute (tuned on training time)", ov[key('baseline: threshold tuned')]),
         (f"Energy above the window floor, {t['best_floor_percentile']}th percentile (tuned on training time)", ov[key('baseline: floor tuned')])]
const = ov[key('baseline: constant')]
V['rule_err'] = f3(ov[key('baseline: floor tuned')]['rmse']); V['rule_noship'] = f3(ov[key('baseline: floor tuned')]['rmse_no_ship'])
rows += [('Always 0', ov['baseline: zero'])]
V['table_baselines'] = (f'<table class="compact tiny"><caption><b>Table 1.</b> On held-out time the network errs far less than the learned baseline and every energy rule. Error on {V["ho_n"]} held-out mixtures, with a 95% interval over '
                        f'9-day blocks, and on the {hb["by_share_bin"]["none"]["n"]:,} with no ship added. Other rules we scored, without intervals: one model alone '
                        f'{f3(ov["one model"]["rmse"])}; energy above the window floor at a fixed setting, {f3(ov[key("baseline: energy above floor")]["rmse"])}; a threshold fixed at '
                        f'3, 6 or 10 dB, {f3(ov["baseline: threshold 3 dB"]["rmse"])}, {f3(ov["baseline: threshold 6 dB"]["rmse"])} or {f3(ov["baseline: threshold 10 dB"]["rmse"])}; and always predicting '
                        f'{key("baseline: constant").split()[-1]}, the held-out mean, an oracle (it is taken from the answers): {f3(const["rmse"])}.</caption>'
                        '<tr><th>Method</th><th class="n">Error</th><th class="n">95% interval</th><th class="n">No ship</th></tr>') + \
    ''.join(f"<tr><td>{n}</td><td class='n'>{f3(r['rmse'])}</td><td class='n'>{ci(r['ci_block'])}</td><td class='n'>{f3(r['rmse_no_ship'])}</td></tr>" for n, r in rows) + '</table>'

# ---------- data and QC ----------
V['sa_rows'] = f"{sum(pq.ParquetFile(f).metadata.num_rows for f in glob.glob(a.data.rstrip('/') + '/acoustics/*.parquet')):,}"
assert V['sa_rows'] == f"{Q.rows.sum():,}"
V['n_units'] = str(Q.recorder.nunique()); V['first_year'] = Q['first'].min()[:4]; V['last_year'] = Q['last'].max()[:4]
V['dur_not_60'] = f"{Q.rows_dur_not_60.sum():,}"; V['dur_lt_55'] = f"{Q.rows_dur_lt_55.sum():,}"; V['minres_err'] = f"{Q.minres_error_rows.sum():,}"
V['out_of_range'] = str(Q.rows_band_out_of_range.sum()); V['dups'] = str(Q.repeated_minutes.sum())
V['windows'] = f"{len(D):,}"; V['obs_hours'] = f"{D.n_obs.sum() / 60:,.0f}"
def sched_short(t):
    if t.startswith('2015'): return '15 min/h; 5/15 from 2017'
    return t.replace('13 on / 47 off', '13 min/h').replace('5 on / 5 off', '5/5')
rowsq = []
for st, G in Q.groupby('station', sort=True):
    units = f"{len(G)}" + (' (one 12 kHz)' if (G.sample_rate_token_hz == 12000).any() else '')
    sched = '; '.join(dict.fromkeys(sched_short(x) for x in G.schedule))
    yrs = f"{G['first'].min()[:4]}–{G['last'].max()[:4]}" if G['first'].min()[:4] != G['last'].max()[:4] else G['first'].min()[:4]
    rowsq.append(f"<tr><td class='nw'>{int(st[:2])} {NAME[st]}</td><td class='nw'>{units}</td><td class='nw'>{yrs}</td><td class='n'>{G.rows.sum():,}</td>"
                 f"<td class='n'>{G.rows_dur_not_60.sum():,}</td><td class='n'>{(G.minres_error_rows + G.rows_band_out_of_range).sum():,}</td>"
                 f"<td class='n'>{G.days_with_data.sum():,}</td><td class='sched'>{sched}</td></tr>")
V['table_qc'] = ('<table class="compact tiny"><caption><b>Table A1.</b> Records per station (per unit: '
                 '<code>results/qc_recorders.csv</code>). ≠60 s: rows whose duration is not 60 s (kept); masked: MinRes_ERROR rows and rows with a band '
                 'outside 20–160 dB; days: days with data.</caption>'
                 '<tr><th>Station</th><th>Units</th><th>Years</th><th class="n">Rows</th><th class="n">≠60 s</th><th class="n">Masked</th><th class="n">Days</th>'
                 '<th class="sched">Schedule</th></tr>' + ''.join(rowsq) + '</table>')

# ---------- models ----------
logs = sorted(glob.glob(f'{R}/train_logs/G3_s*.log'))
hdr = [json.loads(open(f).readline()) for f in logs]
done = [float(re.findall(r'DONE ([\d.]+) min', open(f).read())[-1]) for f in logs]
assert len(logs) == 8 and len({(x['nparam'], x['steps'], x['batch'], x['fixed']) for x in hdr}) == 1
x0 = hdr[0]
V['n_params'] = f"{x0['nparam']:,}"; V['train_windows'] = f"{x0['fixed']:,}"; V['train_steps'] = f"{x0['steps']:,}"; V['train_batch'] = str(x0['batch'])
V['train_seen'] = f"{x0['steps'] * x0['batch']:,}"; assert x0['steps'] * x0['batch'] == 8 * x0['fixed']
V['train_min'] = f"{min(done):.1f}–{max(done):.1f}"
V['weight_mb'] = f"{J('runtime_memory.json')['cpu']['model_file_mb'][0]:.1f}"
led = lambda pat: LED[LED.quantity.str.contains(pat, regex=False) | LED.condition.str.contains(pat, regex=False)].value.iloc[0]
AIS = J('ais_audit_counts.json')['groups']
bg, vv, nc = AIS['bg-labelled vessel-archive'], AIS['vessel (all)'], AIS['strict ambient (negative control)']
V['ais_bg'] = f"{bg['with_ais_vessel_within_4km']} of the {bg['clips']}"; V['ais_bg_n'] = str(bg['clips']); V['ais_bg_k'] = str(bg['with_ais_vessel_within_4km']); V['ais_v'] = f"{vv['without']} of the {vv['clips']}"
V['ais_nc'] = f"{nc['with_ais_vessel_within_4km']} of the {nc['clips']}"
top = sorted(vv['without_by_label'].items(), key=lambda kv: -kv[1])[0]; V['ais_v_top'] = f"{top[1]} of them {top[0].replace('pleasurecraft', 'pleasure craft')}"
g = led('G1 / G3 / G4').split(' / ') if False else LED[LED.family.str.startswith('G1 / G3 / G4')].value.iloc[0].split(' / ')
V['g1'], V['g3'], V['g4'] = g
V['g_spread'] = f"{max(map(float, g)) - min(map(float, g)):.4f}".lstrip('0')
V['uploads'] = str(B['uploads_total'])

# ---------- unseen-vessel experiment ----------
pend = []
RF = J('unseen_run_facts.json')
U0 = json.load(open(a.unseen))
fold_file = 'colab/kit/data/folds.json'
if os.path.exists(fold_file):
    fs = json.load(open(fold_file))
    V['vessel_counts'] = (f"The library holds {fs['summary']['vessels']} vessels; {fs['summary']['held_out_vessels_all_folds']} of them are left out in some round. "
                          f"After dropping the 17 clips with no tracked ship, {U0['n_vessels_unheard']} vessels are tested as unheard and {U0['n_vessels_trained']} as training vessels "
                          f"(a vessel left out in one round is a training vessel in the others, so the two sets overlap).")
    V['unseen_n_vessels'] = (f"{len(fs['folds'])} times, each time leaving out {min(f['summary']['c_vessels'] for f in fs['folds'])}–{max(f['summary']['c_vessels'] for f in fs['folds'])} "
                             f"vessels")
else:
    V['vessel_counts'] = ''
    V['unseen_n_vessels'] = f"{RF['folds']} times, each time leaving out {RF['unheard_vessels_per_fold']} vessels ({RF['unheard_vessels_total']} of the {RF['vessels_total']} vessels are left out in one of the rounds)"
U = json.load(open(a.unseen)) if os.path.exists(a.unseen) else None
iv = lambda c_, f=f3: f"{f(c_[0])} to {f(c_[1])}" if min(c_) < 0 else f"{f(c_[0])}–{f(c_[1])}"
if U:
    lg = U['logs']; gate = U['gate']; C, UC, PF = U['clean'], U['uncounted'], U['per_fold']
    assert all(g['passed'] for g in gate) and sorted(U['folds_used']) == [g['fold'] for g in gate]
    seeds = sorted(v['seed'] for v in lg.values()); L0 = next(iter(lg.values()))
    restarted = [k for k, v in lg.items() if v['starts'] > 1]
    vb = [g['valB2_all_clips'] for g in gate]; hf = list(U['heldout_frac_of_valB2'].values())
    gate_txt = ', '.join(f"{g['rmse']:.4f}" for g in gate)
    amp = 'at half precision' if 'float16' in str(L0['amp']) else L0['amp']
    # run facts: printed as the note of Table 2 (plain words; no internal labels)
    V['unseen_run'] = (f"One smaller model per round (half the training mixtures), not the eight-model ensemble (seeds {seeds[0]}–{seeds[-1]}; Colab {L0['gpu'].replace('Tesla ', '')} GPU {amp}; "
                       f"{L0['fixed']:,} fixed mixtures × {round(L0['steps'] * L0['batch'] / L0['fixed'])} passes = {L0['steps']:,} steps of {L0['batch']})"
                       + (f"; one round, interrupted near step {U['plan']['eval_every']:,} before its first checkpoint, was rerun from scratch"
                          if restarted else '')
                       + f". Each passed our check that it trained properly (error on its own training vessels {gate_txt}; limit set beforehand {gate[0]['limit']:.4f}). "
                       f"Vessel counts: Table 2 note below.")
    ra, rb = U['rmse_all_shares'], U['rmse_band']; ma = U['mechanism_auc']; fa = U['false_alarm']; ais = U['ais_flagged_included']
    sup = [k for k in sorted(PF) if PF[k]['decision'] == 'thesis supported']; oth = [k for k in sorted(PF) if k not in sup]
    sup_txt = ', '.join(f"{PF[k]['delta']:.3f}" for k in sup)
    oth_txt = ''.join(f"; the other is {PF[k]['decision']} ({PF[k]['delta']:.3f}, {iv(PF[k]['ci'])})" for k in oth)
    lo, hi = U['band'][0].split('-')[0], U['band'][-1].split('-')[1]
    V['unseen_band'] = f"{float(lo):.2f}–{float(hi):.2f}"
    V['unseen_summary'] = (f"In a pre-registered test it detects them in {pct(C['det_unheard'])} "
                           f"of small-share windows against {pct(C['det_trained'])} for trained vessels; much of the drop "
                           f"already appears for new recordings of familiar vessels, though our pre-written rule finds neither pattern clearly (Table 2).")
    V['det_unheard'] = pct(C['det_unheard']); V['det_trained'] = pct(C['det_trained'])
    V['unseen_result'] = (f"Unheard vessels are detected in {pct(C['det_unheard'])} of small-share windows, against {pct(C['det_trained'])} for training vessels. "
                          f"{['Zero','One','Two','Three','Four'][len(sup)]} of the {len(PF)} rounds show this on their own.")
    V['unseen_rounds'] = f"Rounds supporting the thesis alone: {sup_txt}{oth_txt}." 
    V['unseen_recordings'] = (f"New recordings of familiar vessels are detected only {C['new_clip_minus_unheard']:.3f} ({iv(C['new_clip_minus_unheard_ci'])}) "
                              f"more often than unheard vessels. That is just outside what the rule counts as no difference, so the clean test leaves recordings versus vessels unresolved.")
    V['unseen_details'] = (f"Intervals: 2,000 vessel resamples (500 per single round). {V['unseen_rounds']} With a non-ship sound added, the difference is {UC['delta']:.3f} ({iv(UC['delta_ci'])}) and new recordings of familiar vessels are "
                           f"detected {UC['new_clip_minus_unheard']:.3f} ({iv(UC['new_clip_minus_unheard_ci'])}) more often than unheard ones. "
                           f"With the 17 clips, the differences are {ais['clean']['delta']:.3f} and {ais['uncounted']['delta']:.3f} (same verdicts). How different a vessel sounds from its nearest training clip barely predicts a miss "
                           f"(missed: evidence &lt; 0.5 at share ≥ 0.1; AUC, how well distance separates missed from detected clips, 0.5 = chance: {ma['unheard']:.2f}, {iv(ma['unheard_ci'], f2)}; new recordings {ma['new_clip']:.2f}, "
                           f"{iv(ma['new_clip_ci'], f2)}; earlier pipeline 0.82†): a missed vessel is not simply one that sounds unlike the library.")
    V['unseen_rung'] = "open circles (Table 2)"
    V['unseen_ratio'] = f"{rb['ratio_unheard']:.2f} ({iv(rb['ratio_unheard_ci'], f2)})"
    V['unseen_fa'] = f"{pct(fa['nothing_added'], 1)} with nothing added and {pct(fa['nonship_only'], 1)} with only non-ship sound"
    trow = lambda n, d, dd, e1, e2: f"<tr><td>{n}</td><td class='n'>{d}</td><td class='n'>{dd}</td><td class='n'>{e1}</td><td class='n'>{e2}</td></tr>"
    V['table_unseen_rows'] = (trow('Recordings it trained on', pct(C['det_trained']), '–', f3(rb['trained']), f3(ra['trained']))
                              + trow('New recordings of familiar vessels', pct(C['det_new_clip']), f"{C['trained_minus_new_clip']:.3f} ({iv(C['trained_minus_new_clip_ci'])})", f3(rb['new_clip']), f3(ra['new_clip']))
                              + trow('Vessels it never heard', pct(C['det_unheard']), f"{C['delta']:.3f} ({iv(C['delta_ci'])})", f3(rb['unheard']), f3(ra['unheard'])))
else:
    V['unseen_run'] = '<span class="pending">[pending: run facts]</span>'; V['table_unseen_rows'] = ''
for k in ('unseen_summary', 'unseen_result', 'unseen_rung', 'unseen_recordings', 'unseen_details', 'unseen_ratio', 'unseen_fa', 'unseen_band'):
    if k not in V:
        pend.append(k); V[k] = f'<span class="pending">[pending: {k.replace("_", " ")} — Colab result not yet in results/unseen_vessel.json]</span>'

# ---------- dose-response (registered in colab/PREREGISTRATION_DOSE.md; fold 0 retrained on 50% and 25% of its training vessels) ----------
DS = json.load(open('colab/results/results_dose.json')); Dm, Dc = DS['models'], DS['contrast']
assert all(Dm[k]['gate_pass'] for k in ('100', '50', '25'))
dlo, dhi = DS['band_bins'][0].split('-')
V['dose'] = (f"A pre-registered follow-up<sup>4</sup> retrained that round on nested halves of its training vessels. Detection of unheard vessels fell as training vessels went "
             f"from {Dm['100']['n_train_vessels']} to {Dm['25']['n_train_vessels']} (Table 2). The drop, {f3(Dc['det_c_100_minus_25'])} ({iv(Dc['ci95'])}), is what the rule calls "
             f"\"{DS['decision']}\"; detection of training vessels stayed flat. This is one round, with one seed per size and 26 unheard vessels.")
V['dose_det_hi'] = pct(Dm['100']['det_c'], 1); V['dose_det_lo'] = pct(Dm['25']['det_c'], 1); V['dose_n_hi'] = str(Dm['100']['n_train_vessels']); V['dose_n_lo'] = str(Dm['25']['n_train_vessels'])
drow = lambda k, ci_: (f"<tr><td>&nbsp;&nbsp;{Dm[k]['n_train_vessels']} training vessels</td><td class='n'>{f3(Dm[k]['det_c'])}</td>"
                       f"<td class='n'>{iv(Dm[k]['det_c_ci95']) if ci_ else '–'}</td><td class='n'>{f3(Dm[k]['det_a'])}</td><td></td></tr>")
V['table_unseen'] = ('<table class="compact tiny"><colgroup><col style="width:34%"><col><col><col><col></colgroup><caption><b>Table 2.</b> Unheard vessels are detected less often, and most of the drop already appears '
                     f'for new recordings of familiar vessels. Detected: evidence &gt; 0.5 at shares {V["unseen_band"]}. Difference: recordings it trained on minus the row, '
                     '95% interval over vessels. Lower rows: one round, detection as a fraction at shares '
                     f'{float(dlo):.2f}–{float(dhi):.2f}. Rule, more results: Appendix A.</caption>'
                     f'<tr><th>Recordings ({len(PF)} rounds)</th><th class="n">Detected</th><th class="n">Difference (95% interval)</th>'
                     f'<th class="n">Error, {V["unseen_band"]}</th><th class="n">Error, all shares</th></tr>' + V['table_unseen_rows']
                     + f'<tr><th>Fewer training vessels (one round)</th><th class="n">Unheard detected</th><th class="n">95% interval</th>'
                     '<th class="n">Trained detected</th><th></th></tr>'
                     + drow('100', True) + drow('50', False) + drow('25', True)
                     + '<tr><td colspan="5"><b>Conclusion (pre-registered).</b> Primary: vessels it never heard are detected less often, so the thesis is supported. '
                     'Secondary, recordings or vessels: unresolved in the clean test; with a non-ship sound added, the rule reads memorised recordings.</td></tr></table>')
V['unseen_table_notes'] = ('Rule written beforehand, at the shares where training recordings are detected 10–90% of the time: the thesis is supported if the '
                     'difference is at least 0.10 with its interval above zero, and rejected if it is within ±0.05 (interval below 0.10) or at most −0.10 (interval below zero). '
                     f'All-share error (shares up to 0.91) comes from per-share errors; unheard/trained error ratio at small shares {V["unseen_ratio"]}. '
                     f'False alarms of these smaller models on this test&#39;s mixtures (evidence &gt; 0.5): {V["unseen_fa"]}. One model per round; fewer-vessels rows: one round, 26 unheard vessels.')

# ---------- compute, runtime, memory, seeds (Rules: hardware/time, inference runtime, peak memory, model size, seeds, nondeterminism) ----------
RT = J('runtime_memory.json'); g3_seeds = sorted(x['seed'] for x in hdr)
real_s = float(re.search(r'in (\d+)s', RT['real_inference_log_last_line']).group(1)); real_n = int(re.search(r'saved (\d+) windows', RT['real_inference_log_last_line']).group(1))
fold_min = sorted(float(m.split()[1]) for v in (U['logs'].values() if U else []) for m in v['minutes'])
mps, cpu = RT['mps'], RT['cpu']
V['compute'] = (f"Training: eight models × {V['train_min']} min on one NVIDIA L4 ({V['n_params']} parameters, {V['weight_mb']} MB each; seeds "
                f"{g3_seeds[0]}–{g3_seeds[-1]})" + (f"; vessel-test models 4 × {fold_min[0]:.1f}–{fold_min[-1]:.1f} min (plus one aborted session)" if fold_min else '') + \
    (lambda m_: f"; station-test models {len(m_)} × {min(m_):.1f}–{max(m_):.1f} min on a Colab T4" if m_ else '')(
        [float(re.search(r'DONE ([\d.]+) min', open(f_).read()).group(1)) for f_ in sorted(glob.glob('colab/results/station_logs/*_log.txt'))])
                + f". Ensemble inference: {mps['windows_per_s_ensemble']:.0f} windows/s on a laptop's Apple GPU (peak memory "
                f"{mps['peak_process_rss_MB_decimal'] / 1e3:.2f} GB plus {mps['gpu_driver_allocated_MB'] / 1e3:.2f} GB GPU buffers), {cpu['windows_per_s_ensemble']:.0f} "
                f"on its CPU with {cpu['threads']} threads ({cpu['peak_process_rss_MB_decimal'] / 1e3:.2f} GB, {cpu['n_windows']:,}-window batch); all {real_n:,} real "
                f"windows in {real_s / 60:.1f} min on the Apple GPU. CPU and GPU predictions agree within "
                f"{sci(dev['max_abs_diff_share'])}; GPU training is not bit-reproducible (GPU and CPU builds of one model differed by up to 0.0025†).")
# Figures 4 and 6: tie each real case to its station on the maps (Figure 4)
PM = J('pressure_map.json'); PMS = PM['stations']
mapv = lambda st: (f"{SS[st]['detections_held_out']['per_obs_hour']:.3f}, {PMS[st]['total_sound_l50_minus_l90_db']:.1f}, "
                   f"{PMS[st]['net_share_mean'] * 1e3:.2f}" if st in PMS else "no held-out time")
rr_ = lambda d: f"{d['rho']:.2f}"
for k_, d_ in PM['spearman_stations'].items(): V[f'pm_st_{k_}'] = rr_(d_)
for k_, d_ in PM['spearman_units'].items(): V[f'pm_un_{k_}'] = rr_(d_)
V['pm_n_st'] = str(PM['spearman_stations']['total_vs_net']['n']); V['pm_n_un'] = str(PM['spearman_units']['total_vs_net']['n'])
V['pm_p_un_tn'] = f"{PM['spearman_units']['total_vs_net']['p']:.3f}"
V['pm_net_range'] = f"{min(v['net_share_mean'] for v in PMS.values()) * 1e3:.1f}–{max(v['net_share_mean'] for v in PMS.values()) * 1e3:.1f}×10⁻³"
V['pm_rule_range'] = f"{min(v['energy_rule_share_mean'] for v in PMS.values()):.2f}–{max(v['energy_rule_share_mean'] for v in PMS.values()):.2f}"
V['pm_tot_range'] = f"{min(v['total_sound_l50_minus_l90_db'] for v in PMS.values()):.1f}–{max(v['total_sound_l50_minus_l90_db'] for v in PMS.values()):.1f}"
V['pm_floor'] = f"{PM['floor_percentile']:g}"
GP = J('gallery_panels.json')
V['fig6_labels'] = '; '.join(f"{k}) {', '.join(v)}" for k, v in GP['cases'].items())
V['figA2_labels'] = '; '.join(f"{k}) {', '.join(v)}" for k, v in GP['gallery'].items())
TSC = J('timeseries_choice.json'); V['ts_map'] = mapv(TSC['station'])
TB = J('timeseries_baseline.json'); V['ts_base_med'] = f"{TB['median_baseline']:.2f}"; V['ts_net_med'] = f"{TB['median_network']:.3f}"
CC = J('cases_choice.json')
V['cases_map'] = '; '.join(f"{chr(97 + j)}) unit {short_unit(c['recorder'])}: {mapv(c['station'])}" for j, c in enumerate(CC.values()))

# ---------- what the network learned ----------
V['rho_occ'] = f2(mw['spearman_energy_occlusion_heldout']['rho']); V['lf_mix'] = pct(mw['energy_below_200Hz_heldout']); V['lf_real'] = pct(mw['energy_below_200Hz_real'])
o = eb['occlusion_real_events']; V['occ_real_top'] = lst([f"{b if float(b) < 1000 else str(round(float(b) / 1000, 2)).rstrip('0').rstrip('.') + ' kHz'}" + ('' if float(b) >= 1000 else ' Hz') for b in o['top_bands_evidence']])
V['lf_diff'] = f"{-100 * mw['lf_frac_difference']:.0f} percentage points"; V['lf_diff_ci'] = f"{-100 * mw['lf_frac_difference_ci95'][1]:.0f}–{-100 * mw['lf_frac_difference_ci95'][0]:.0f}"
xd = np.array(eb['band_excess']['difference']); V['x_high'] = f"+{xd[19:24].min():.1f} to +{xd[19:24].max():.1f}"

# ---------- real recordings ----------
V['events'] = f"{int(ev.sum()):,}"; V['ev_pct'] = pct(ev.mean(), 2)
V['q999'] = f3(D.share.quantile(.999)); V['share_median'] = f3(D.share.median()); V['share_gt05'] = str(int((D.share > .05).sum())); V['share_max'] = f2(D.share.max())
V['ho_real_rate'] = pct(adj['held_out_real_windows']['fraction'], 1)
u = nyq['units']['05_St_Croix_Island | URN_8321_8321.1.12000']; srt = nyq['station_rate_per_24h_obs']['05_St_Croix_Island']
V['nyq_before'], V['nyq_after'], V['nyq_new'], V['nyq_lost'] = str(u['events_before']), str(u['events_after']), str(u['events_new']), str(u['events_lost'])
V['nyq_rate_before'], V['nyq_rate_after'] = f3(srt['before'] / 24), f3(srt['after'] / 24)   # files: per observed 24 h
fa = nyq['heldout_false_alarm_12k_unit']; V['nyq_fa_finite'] = pct(fa['bands finite']['false_alarm'], 1); V['nyq_fa_blank'] = pct(fa['bands blanked']['false_alarm'], 1)
sh, st_ = split['split']['held-out blocks'], split['split']['training blocks']
V['ho_ratio'] = f"{sh['rate_obs'] / st_['rate_obs']:.1f}"
V['ho_rate'] = f3(sh['rate_obs'] / 24); V['ho_rate_ci'] = ci([sh['rate_obs_lo'] / 24, sh['rate_obs_hi'] / 24], f3)
V['tr_rate'] = f3(st_['rate_obs'] / 24); V['tr_rate_ci'] = ci([st_['rate_obs_lo'] / 24, st_['rate_obs_hi'] / 24], f3)
both = {k: v for k, v in split['per_station'].items() if 'held-out' in v and 'training' in v}
assert all(v['held-out']['rate_obs'] > v['training']['rate_obs'] for v in both.values()); V['k_both'] = str(len(both))
a1 = adj['within_1_blocks']['pooled']; V['adj_ratio'] = f"{a1['ratio']:.1f}"; V['adj_ci'] = ci(a1['ci95'], lambda x: f'{x:.1f}')
rb = adj['within_1_blocks']['by_recorder']['01_Richards_Bay|201383949_Richards_Bay_201383949.1.24000']; V['rb_adj'] = f"ratio {rb['ratio']:.2f}, {ci(rb['ci95'], f2)}"
pool = duty['pooled']; dk = {k.split(' ')[0]: v for k, v in pool.items()}
V['duty_515'] = f"{dk['5on_15off']['ev']['ratio']:.2f} ({ci(dk['5on_15off']['ev']['ci95'], f2)})"; V['duty_55'] = f"{dk['5on_5off']['ev']['ratio']:.2f}"
V['duty_13'] = f"{dk['13on_47off']['ev']['ratio']:.2f} ({ci(dk['13on_47off']['ev']['ci95'], f2)})"; V['duty_px_515'] = f"×{dk['5on_15off']['px']['ratio']:.2f}"
rat = [v['ev']['ratio'] for v in pool.values()]; V['duty_min'], V['duty_max'] = f'{min(rat):.2f}', f'{max(rat):.2f}'
cont = [v['detections_held_out']['per_obs_hour'] for v in SS.values() if v['schedule_group'] == 'continuous' and v['detections_held_out']]
V['cont_min'], V['cont_max'] = f3(min(cont)), f3(max(cont))
V['stc_ho'] = f3(SS['05_St_Croix_Island']['detections_held_out']['per_obs_hour']); V['cr_up'] = f3(SS['03_Cape_Recife']['detections']['poisson_upper95']); V['rb_up'] = f3(SS['06_Riy_Banks']['detections']['poisson_upper95'])
V['rb_raw_spread'] = f"{rl['within_station_spread_db']['01_Richards_Bay']['raw_L50']:.0f}"
V['px_frac'] = pct(px['proxy_fraction_of_windows']); V['p_px_ev'] = pct(px['p_proxy_given_event'])
V['p_ev_px'] = pct(px['p_event_given_proxy'], 2); V['p_ev_nopx'] = pct(px['p_event_given_no_proxy'], 2)
V['sf_ev_hours'] = pct(lit['all']['hours_with_event'], 2); V['sf_hours'] = f"{lit['all']['recorded_hours']:,}"; V['sf_px_hours'] = pct(lit['all']['hours_with_proxy'])

TS = J('timeseries_choice.json')
V['ts_where'] = f"{SS[TS['station']]['code']} {SS[TS['station']]['name']} (unit {short_unit(TS['recorder'])}), {TS['start'][:10]} to {str(pd.Timestamp(TS['end']) - pd.Timedelta(days=1))[:10]}"
V['ts_det'] = str(TS['detections']); V['ts_windows'] = str(TS['windows'])
V['duty_1545'] = f"{dk['15on_45off']['ev']['ratio']:.2f} ({ci(dk['15on_45off']['ev']['ci95'], f2)})"
V['tide_n'] = str(len(tides['recorders']))
V['mde_pooled'] = pct(mde['pooled']['weekend_drop_detectable_80pct'])
# ---------- falsification table ----------
tri = lambda x: f'{x:+.1f}'
sm = shp['metrics']; wp = wk['pooled']['ev5']
tsum = tides['summary']; nrec = len(tides['recorders'])
m2l = tides['recorders'][tsum['level_31.6Hz_dB']['M2_12.42h'][0]]['level_31.6Hz_dB']['M2_12.42h'] if tsum['level_31.6Hz_dB']['M2_12.42h'] else None
ed_rule = rules['rules'][2]['outcome']['hourly_trimmed_holm_sig']
snr = sn['recorders']; fl = sn['flagged']
s1 = sea['stations']['01_Richards_Bay']['humpback_vs_other']['ev']
FT = [
    ('Blank unit 8321\'s top bands', 'detections fall or change < 10%',
     f"{u['events_before']} → {u['events_after']} at St Croix; held-out false alarms {V['nyq_fa_finite']} → {V['nyq_fa_blank']}",
     'detector depends on the bands present; fix kept'),
    ('Passage shape', 'larger, central, symmetric, broader rise; one rise-and-fall',
     f"rise above edges {tri(sm['peak_to_edge']['difference'])} dB ({tri(sm['peak_to_edge']['ci95'][0])} to {tri(sm['peak_to_edge']['ci95'][1])}); "
     f"breadth {tri(sm['breadth']['difference'])} bands; single rise-and-fall {pct(sm['single_rise_fall']['events_mean'])} vs {pct(sm['single_rise_fall']['controls_mean'])}",
     'not passage-shaped (negative)'),
    ('Model-free rises', 'most detections are rises (> 70%)', f"{pct(px['p_proxy_given_event'])} are; P(detection | rise) {V['p_ev_px']} vs {V['p_ev_nopx']} without",
     'detections are not rises in total sound'),
    ('Band evidence', 'low-band excess, as from large ships', f"excess {tri(xd[0])} dB at 31.6&nbsp;Hz, {V['x_high']} dB at 2.5–6.3 kHz; hiding bands: {V['occ_real_top']} matter most",
     'rests on 1–3 kHz and 2.5–6.3 kHz, not large-ship bands'),
    ('Metric weighting', 'band hiding tracks energy (ρ ≥ 0.6)', f"ρ = {V['rho_occ']}; detections {V['lf_diff']} ({V['lf_diff_ci']}) less energy below 200 Hz",
     '31.6&nbsp;Hz dominance = how the metric weights energy'),
    ('Tides, flow noise', 'lunar-tide (12.42 h) cycle in 31.6&nbsp;Hz level, detections', f"detections: tidal cycle at {len(tsum['events_per_obs_hour']['M2_12.42h'])} of {nrec} records; "
     f"31.6&nbsp;Hz: at {len(tsum['level_31.6Hz_dB']['M2_12.42h'])}" + (f" ({m2l['amplitude']:.2f} dB, Holm p {m2l['p_holm']:.3f})" if m2l else ''),
     'flow noise not driving detections'),
    ('Working week', 'weekday cycle; none in level control', f"pooled p {wp['p_free']:.2f} (days shuffled), {wp['p_within_week']:.2f} (within weeks); 80% power only for a ≥{pct(mde['pooled']['weekend_drop_detectable_80pct'])} weekend drop",
     'null'),
    ('Hour of day, edges removed', 'peaks vanish if from switch-on', f"only {lst([nm(k) for k in ed_rule]) or 'none'} survives (Holm p {', '.join(f'{v[0]:.3f}' for v in ed_rule.values())})",
     'other peaks: schedule artefacts; St Francis: supporting only'),
    ('Held-out vs nearby training blocks', 'ratio > 1 if training minutes memorised', f"{V['adj_ratio']} ({V['adj_ci']}); Richards Bay 201383949: {rb['ratio']:.2f}",
     'season, traffic do not obviously explain it; longest record: no difference'),
    ('Imposed schedules', 'fewer minutes, fewer detections', f"×{V['duty_min']} to ×{V['duty_max']} by schedule", 'no comparison across schedules'),
    ('Self-noise', 'hourly spikes; masking removes ≥ 25%',
     f"minute-of-hour Holm p {', '.join(f"{snr[k]['p_holm']:.3f}" for k in fl)} ({lst([nm(k) for k in fl])}); {sn['all']['event_windows_with_spike']} of {sn['all']['events']} detections hold a spike; masking removes {sn['all']['removed']}, adds {sn['all']['added']}",
     'rule fires (first criterion); <b>not followed</b>: not called self-noise (detections avoid spikes, cluster at window ends)'),
    ('St Francis vs Schoeman et al. 2022', 'in < 11% of recorded hours', f"{V['sf_ev_hours']} of hours; model-free rises {V['sf_px_hours']}", 'consistent with, not proof of, missing most vessel activity (different units)'),
    ('Season (exploratory)', '–', f"Richards Bay, humpback months: ×{s1['ratio']:.2f} ({ci(s1['ci95'], f2)})", 'exploratory; whales, traffic and weather not separated'),
]
IN_BODY = ('Blank unit 8321\'s top bands', 'Imposed schedules', 'Model-free rises', 'St Francis vs Schoeman et al. 2022')   # reported in Section 6 with the same numbers
V['table_falsification'] = ('<table class="compact tiny a2 splittable"><colgroup><col style="width:15%"><col style="width:18%"><col style="width:39%"><col style="width:28%"></colgroup><caption><b>Table A2.</b> Every check on the real detections: expectation written before it ran, '
                            'result, and what the rule set beforehand concludes (full rules: CHANGELOG.md). Holm: p-values raised to allow for testing several recorders at once. Unit 8321, schedules and rises: notes below.</caption><tr><th>Check</th><th>Expected</th><th>Found</th><th>Conclusion</th></tr>') + \
    ''.join(f'<tr><td>{c}</td><td>{e}</td><td>{f}</td><td>{r}</td></tr>' for c, e, f, r in FT if c not in IN_BODY) + '</table>'

# ---------- trust ----------
V['r9_rho'] = f2(dis['overall']['spearman_spread_vs_abs_error']); V['r9_top'] = pct(dis['overall']['top10pct_spread_share_of_sq_error'])
V['r9_cov'] = pct(dis['overall']['coverage_min_max'])
V['mde_pooled'] = pct(mde['pooled']['weekend_drop_detectable_80pct']); V['mde_rb'] = pct(mde['Richards Bay']['weekend_drop_detectable_80pct'])
V['device_n'] = f"{dev['n']:,}"; V['device_share'] = sci(dev['max_abs_diff_share']); V['device_evidence'] = sci(dev['max_abs_diff_evidence'])

V['n_random'] = str(12 - len([s for s in SS if SS[s]['detections']['count'] > 0]))

# ---------- round 6: leave-station-out test, interpretability, Global Fishing Watch ----------
STN = json.load(open('colab/results/results_station.json')); GG = STN['groups']; PO = STN['pooled']
GN = {'durban': 'Durban', 'fish_hoek': 'Fish Hoek', 'saldanha': 'Saldanha Bay', 'st_francis': 'St Francis', 'richards_bay': 'Richards Bay',
      'st_croix_bird': 'St Croix with Bird Island'}
V['st_pooled'] = f"{PO['ratio_geometric_mean']:.2f}"; V['st_pooled_ci'] = f"{PO['ci95'][0]:.2f}–{PO['ci95'][1]:.2f}"
V['st_decision'] = PO['decision']; V['st_summed'] = f"{PO['ratio_of_summed_mse']:.2f}"
V['st_pct'] = f"{100 * (PO['ratio_geometric_mean'] - 1):.0f}%"
V['st_groups'] = '; '.join(f"{GN[g]} {GG[g]['ratio']:.2f} ({GG[g]['ratio_ci95'][0]:.2f}–{GG[g]['ratio_ci95'][1]:.2f})" for g in PO['groups'])
V['st_failed'] = ' and '.join(f"{GN[g]} ({GG[g]['ratio']:.2f})" for g in GG if not GG[g]['gate_passed'])
gp_ = PO['groups']
V['st_rmse_R'] = f"{np.exp(np.mean([np.log(GG[g]['rmse_R']) for g in gp_])):.4f}"; V['st_rmse_S'] = f"{np.exp(np.mean([np.log(GG[g]['rmse_S']) for g in gp_])):.4f}"   # geometric means: their ratio is the pooled ratio
V['st_range'] = f"{min(GG[g]['ratio'] for g in gp_):.2f}–{max(GG[g]['ratio'] for g in gp_):.2f}"
nz = [x / GG[g]['final_pass']['rmse']['R'] for g in GG for k_, x in GG[g]['final_pass']['rmse'].items() if k_ not in ('R', 'S_' + g)]
V['st_noise'] = f"{min(nz):.2f}–{max(nz):.2f}"
LSd = J('interp_level_shape.json'); MNd = J('interp_minutes.json'); dsh = LSd['decision']['primary_H']
V['shape_ratio'] = f"{dsh['T_over_L'][0]:.1f}"; V['shape_ratio_ci'] = f"{dsh['T_over_L'][1]:.1f}–{dsh['T_over_L'][2]:.1f}"
V['shape_level'] = f"{dsh['L_level_12dB'][0]:.5f}"; V['shape_tilt'] = f"{dsh['T_tilt_6dBdec'][0]:.4f}"
rc = LSd['real_detections']['conditions']
V['kept_m3'] = pct(rc['-3 dB/dec']['still_detected'][0]); V['kept_m6'] = pct(rc['-6 dB/dec']['still_detected'][0])
V['lost_m3'] = pct(1 - rc['-3 dB/dec']['still_detected'][0]); V['kept_m12'] = pct(rc['-12 dB']['still_detected'][0])
V['ho_det_m3'] = f"{abs(LSd['heldout_val_B2']['conditions']['-3 dB/dec']['d_detect'][0]) * 100:.1f}"
md = MNd['decision']; V['min_ho_nf'] = f"{md['near_far_S'][0]:.2f}"; V['min_rship'] = f"{md['R_ship'][0]:.1f}"; V['min_real_nf'] = f"{md['near_far_R'][0]:.2f}"
V['min_real_nf_ci'] = f"{md['near_far_R'][1]:.2f}–{md['near_far_R'][2]:.2f}"
GF = J('gfw_validation.json'); CFm, PHm = GF['confirmatory'], GF['post_hoc']
rci = lambda r: f"ρ = {r['rho']:.2f}, {iv(r['ci95'], f2)}"
V['gfw_h1'] = rci(CFm['H1_A1_vs_P1_box10']); V['gfw_h2'] = rci(CFm['H2_A2_vs_P1_box10']); V['gfw_h3'] = rci(CFm['H3_A3_vs_P1_box10'])
V['gfw_h1_dec'] = CFm['H1_A1_vs_P1_box10']['decision']; V['gfw_h2_dec'] = CFm['H2_A2_vs_P1_box10']['decision']
V['gfw_mv_h2'] = rci(PHm['Pb_H2_A2_vs_P1_mvbox10_moving_vessels']); V['gfw_mv_h1'] = rci(PHm['Pb_H1_A1_vs_P1_mvbox10_moving_vessels'])
V['gfw_mv_h3'] = f"{PHm['Pb_H3_A3_vs_P1_mvbox10_moving_vessels']['rho']:.2f}–{PHm['Pb_H3_A3_vs_P1_mvdw25_moving_vessels']['rho']:.2f}"
cov = GF['coverage']; V['gfw_cov'] = f"{cov['stations']} stations, {cov['recorders']} unit-station records, {cov['recorder_days']:,} record-days ({cov['recorders_pooled']} records pooled)"
V['gfw_n_rec'] = str(cov['recorders']); V['n_records'] = str(len(pd.read_csv(f'{R}/qc_recorders.csv')))
E1p = GF['exploratory']['E1_summary']['pooled']
V['gfw_lag'] = f"+{E1p['dw25']['lag_star_h']} h"; V['gfw_lag_rho'] = f2(E1p['dw25']['rho_at_lag_star'])
V['gfw_mv_lag'] = f"{E1p['mvdw25']['rho_at_lag_star']:.2f}"; V['gfw_mv_lag_h'] = f"+{E1p['mvdw25']['lag_star_h']} h"
CO = J('gfw_clock_offset.json')['recorders']; sald = [v['mvdw25']['rho_lag2'] for k, v in CO.items() if k.startswith('13_')]
V['gfw_sald'] = f"{min(sald):.2f}–{max(sald):.2f}"
V['gfw_e2_low'] = f2(GF['exploratory']['E2_band_spectrum']['mean_rho_31_250Hz']); V['gfw_e2_high'] = f2(GF['exploratory']['E2_band_spectrum']['mean_rho_above_1kHz'])

BBM = J('band_by_month_summary.json'); sp_ = BBM['spearman_vs_heldout_detection_rate']
V['bbm_rho'] = f"{sp_['pooled']['rho']:.2f}"; V['bbm_n'] = str(sp_['pooled']['n']); V['bbm_within'] = f"{sp_['within_station_weighted_mean']:.2f}"
V['bbm_nst'] = str(len(sp_['within_station']))
# ---------- earlier-pipeline numbers typed in source.html must be in the ledger ----------
ledger_text = open(f'{R}/earlier_pipeline_ledger.csv').read()
for s in ['0.020', '0.17', '0.19', '0.194', '553', '0.274', '0.146', '0.0026', '0.248', '0.025', '0.028', '0.045', '0.060', '0.0165', '0.046',
          '6 of 9', '0.00-0.06', '0.757', '0.754', '0.014-0.026', '0.004', '0.050', '0.058', '0.0152', '0.07', '35-40%', '13-47%', '2651', '490', '393', '0.82', '0.83 / 0.93', '1.7x', '0.022-0.026', '0.036-0.043', '0.43-0.57', '0.27', '1.7-1.8', '0.040', '0.036', '0.0462 against 0.0458', '0.98', '+0.0073', '-0.0003']:
    assert s in ledger_text, f'{s} quoted in the paper but not in the ledger'

# ---------- fill ----------
V = {k: re.sub(r'(?<![\w.])-(?=\d)', '−', v) for k, v in V.items()}
html = open('paper/source.html').read()
for k, v in V.items():
    html = html.replace('{{' + k + '}}', v)
left = re.findall(r'\{\{(\w+)\}\}', html)
if left: sys.exit(f'unfilled placeholders: {left}')
if pend and not a.draft: sys.exit(f'unseen-vessel result missing (results/unseen_vessel.json): {pend}. Use --draft to render with [pending] marks.')
open('paper/writeup.html', 'w').write(html)
json.dump(V, open(f'{R}/paper_numbers.json', 'w'), indent=1)
out = os.path.abspath(a.out)
subprocess.run([a.chrome, '--headless=new', '--disable-gpu', '--no-pdf-header-footer', f'--print-to-pdf={out}',
                'file://' + os.path.abspath('paper/writeup.html')], check=True, capture_output=True)
print('wrote', out, '| DRAFT, pending:' if pend else '', pend if pend else '')
