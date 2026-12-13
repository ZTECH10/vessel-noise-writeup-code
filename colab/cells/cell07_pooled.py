# Cell 7 - pooled pre-registered analysis over the folds that pass the gate; saved locally and to Kaggle. Prints the summary to send back.
import os, sys, subprocess, json
BASE = '/content/vessel_unseen'; KIT = f'{BASE}/kit'; OUT = f'{BASE}/out'; STORE = f'{OUT}/kaggle_store'; sys.path.insert(0, KIT)
KAGGLE = bool(os.environ.get('KAGGLE_USERNAME')); plan = json.load(open(f'{OUT}/plan.json'))
R = f'{OUT}/results_pooled.json'
subprocess.run([sys.executable, f'{KIT}/eval_unseen.py', 'analyse', '--out', R, '--windows'] +
               [f'{OUT}/windows_f{k}.npz' for k in plan['folds']], check=True)
if KAGGLE:
    import kagglesync; kagglesync.put(STORE, R, 'results_pooled.json'); kagglesync.sync(STORE, 'pooled results', wait=True)
res = json.load(open(R))
summary = dict(plan=plan, gate=res['gate'], folds_used=res.get('folds_used'),
               clean=dict((k, res['clean'][k]) for k in ('primary', 'recordings_vs_vessels', 'false_alarm', 'rmse_band',
                                                          'mechanism_nearest_training_clip')) if 'clean' in res else res)
print(json.dumps(summary, indent=1, default=str)[:12000])
print('\nFull results:', R, '(also on Kaggle as results_pooled.json)' if KAGGLE else '')
