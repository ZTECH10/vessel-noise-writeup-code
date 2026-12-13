# Cell 6 - per fold: sanity gate + paired evaluation windows (eval_unseen.py build), then that fold's analysis. Re-run safe.
import os, sys, subprocess, json
BASE = '/content/vessel_unseen'; KIT = f'{BASE}/kit'; OUT = f'{BASE}/out'; STORE = f'{OUT}/kaggle_store'; sys.path.insert(0, KIT)
KAGGLE = bool(os.environ.get('KAGGLE_USERNAME')); plan = json.load(open(f'{OUT}/plan.json'))
for k in plan['folds']:
    w, r = f'{OUT}/windows_f{k}.npz', f'{OUT}/results_f{k}.json'
    if not os.path.exists(w):
        subprocess.run([sys.executable, f'{KIT}/eval_unseen.py', 'build', '--fold', str(k), '--model', f'{OUT}/runs/F{k}/model.pt',
                        '--out', w], check=True)
    if not os.path.exists(r):
        subprocess.run([sys.executable, f'{KIT}/eval_unseen.py', 'analyse', '--windows', w, '--out', r, '--ignore_gate'], check=True)
    if KAGGLE:
        import kagglesync; kagglesync.put(STORE, r, f'results_f{k}.json')
if KAGGLE: kagglesync.sync(STORE, 'per-fold results', wait=True)
