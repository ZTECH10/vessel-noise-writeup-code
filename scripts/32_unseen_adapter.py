"""Map the unseen-vessel experiment's pooled result (colab/kit/eval_unseen.py `analyse`, cell 7: results_pooled.json) onto the
fields the paper uses, together with the run facts (results/unseen_run_facts.json). Arms in eval_unseen.py: a = training vessels
(trained clips), c = unheard vessels, b = an unheard clip of a training vessel, bs = trained clips of those same vessels;
E = nothing added. Primary measure: detection(a) − detection(c) in the pre-registered share band.
Usage: python scripts/32_unseen_adapter.py --pooled colab/results/results_pooled.json [--out results/unseen_vessel.json]
"""
import argparse, glob, json, os

ap = argparse.ArgumentParser()
ap.add_argument('--pooled', required=True); ap.add_argument('--facts', default='results/unseen_run_facts.json')
ap.add_argument('--out', default='results/unseen_vessel.json'); ap.add_argument('--runs', default='colab/results/runs')
a = ap.parse_args()
R = json.load(open(a.pooled)); F = json.load(open(a.facts))
if 'error' in R: raise SystemExit(f"pooled result reports an error: {R['error']}")
c = R['clean']; p = c['primary']; r = c['rmse_band']
def pooled_rmse(rows, arm):   # RMSE over all share bins = n-weighted pool of the per-bin RMSEs (exact: same windows)
    n = sum(b[arm]['n'] for b in rows); return (sum(b[arm]['n'] * b[arm]['rmse'] ** 2 for b in rows) / n) ** .5


def arm_block(C):
    p, q = C['primary'], C['recordings_vs_vessels']
    return dict(decision=p['decision'], det_trained=p['det_a'], det_unheard=p['det_c'], delta=p['delta_a_minus_c'], delta_ci=p['ci95'],
                det_new_clip=q['det_b'], new_clip_minus_unheard=q['b_minus_c'], new_clip_minus_unheard_ci=q['b_minus_c_ci95'],
                trained_minus_new_clip=q['a_minus_b'], trained_minus_new_clip_ci=q['a_minus_b_ci95'], recordings_reading=q['reading'])


logs = {}
for g in R['gate']:
    lf = os.path.join(a.runs, f"F{g['fold']}", 'log.txt')
    if os.path.exists(lf):
        L = open(lf).read().splitlines(); h = json.loads(L[0])
        logs[g['fold']] = dict(seed=h['seed'], steps=h['steps'], batch=h['batch'], fixed=h['fixed'], amp=h.get('amp'), gpu=h.get('gpu'),
                               starts=sum(1 for x in L if x.startswith('{"recipe"')), minutes=[x for x in L if x.startswith('DONE')])
diag = {}
for f in glob.glob(os.path.join(os.path.dirname(a.pooled), 'diag_f*.json')):
    d = json.load(open(f)); fw = d['frac_windows']; diag[d['fold']] = fw['unheard_vessel_c'] + fw['unheard_clip_b']
plan = json.load(open(os.path.join(os.path.dirname(a.pooled), 'plan.json')))
rows = c['by_share_bin']; mech = c['mechanism_nearest_training_clip']; fa = c['false_alarm']
out = dict(source=a.pooled, run=F, plan=plan, logs=logs, heldout_frac_of_valB2=diag,
           gate=[dict(fold=g['fold'], rmse=g['gate_rmse'], limit=g['threshold'], passed=g['passed'], size=g.get('size'),
                      valB2_all_clips=g.get('val_B2_all_clips')) for g in R['gate']],
           folds_used=R['folds_used'], band=p['band_bins'],
           n_windows=p['n_windows'], n_vessels_unheard=p['n_vessels']['c'], n_vessels_trained=p['n_vessels']['a'],
           clean=arm_block(c), uncounted=arm_block(R['uncounted']),
           ais_flagged_included=dict(clean=arm_block(c['sensitivity_ais_flagged_included']),
                                     uncounted=arm_block(R['uncounted']['sensitivity_ais_flagged_included'])),
           per_fold={k: dict(delta=v['primary']['delta_a_minus_c'], ci=v['primary']['ci95'], decision=v['primary']['decision'],
                             n_vessels_unheard=v['primary']['n_vessels']['c']) for k, v in R.get('per_fold', {}).items()},
           rmse_band=dict(trained=r['a'], new_clip=r['b'], unheard=r['c'], ratio_unheard=r['ratio_c_over_a'], ratio_unheard_ci=r['ratio_c_over_a_ci95']),
           rmse_all_shares=dict(trained=pooled_rmse(rows, 'a'), new_clip=pooled_rmse(rows, 'b'), unheard=pooled_rmse(rows, 'c'),
                                note='n-weighted pool of by_share_bin RMSEs, all seven share bins, clean condition'),
           mechanism_auc=dict(unheard=mech['c']['auc_dist_refused_gt_detected'], unheard_ci=mech['c']['ci95'],
                              new_clip=mech['b']['auc_dist_refused_gt_detected'], new_clip_ci=mech['b']['ci95']),
           false_alarm=dict(nothing_added=fa['E']['rate'], nothing_added_ci=fa['E']['ci95_station_cluster'],
                            nonship_only=fa['N']['rate'], nonship_only_ci=fa['N']['ci95_station_cluster']))
# flat keys kept for the Fig 1 rung
out.update(decision=out['clean']['decision'], rmse_unheard_vessel=out['rmse_all_shares']['unheard'], rmse_trained_vessel=out['rmse_all_shares']['trained'])
json.dump(out, open(a.out, 'w'), indent=1); print(json.dumps({k: v for k, v in out.items() if k not in ('run', 'logs')}, indent=1))
