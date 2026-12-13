# Cell 5 - train the fold models one after another. Re-run after a disconnect: finished folds are skipped, the running one
# resumes from its checkpoint (local, or the Kaggle copy restored by cell 3). Checkpoint every 10 min, Kaggle every 15 min.
import os, sys, json, shutil, subprocess
BASE = '/content/vessel_unseen'; KIT = f'{BASE}/kit'; OUT = f'{BASE}/out'; STORE = f'{OUT}/kaggle_store'
KAGGLE = bool(os.environ.get('KAGGLE_USERNAME')); plan = json.load(open(f'{OUT}/plan.json'))
for k in plan['folds']:
    run = f'{OUT}/runs/F{k}'; os.makedirs(run, exist_ok=True)
    if not os.path.exists(f'{run}/model.pt') and os.path.exists(f'{STORE}/f{k}_model.pt'):
        shutil.copy(f'{STORE}/f{k}_model.pt', f'{run}/model.pt')
    if os.path.exists(f'{run}/model.pt'):
        print(f'fold {k}: model already trained, skipping'); continue
    cmd = [sys.executable, f'{KIT}/train.py', '--recipe', 'B2ma', '--model', 'old2', '--oldtrain', '1', '--seed', str(k),
           '--batch', '512', '--lr', '0.002', '--fixed', str(plan['fixed']), '--steps', str(plan['steps']),
           '--eval_every', str(plan['eval_every']), '--val', f'{KIT}/data/val_B2.npz',
           '--holdout_vessels', f'{KIT}/data/folds.json', '--fold', str(k), '--out', run, '--ckpt', f'{run}/ckpt.pt', '--ckpt_min', '10']
    if KAGGLE: cmd += ['--kaggle_store', STORE, '--kaggle_prefix', f'f{k}', '--kaggle_min', '15']
    print(f'fold {k}: training ({plan["size"]} size)', flush=True)
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout: print(line, end='', flush=True)
    assert p.wait() == 0, f'fold {k} training failed (re-run this cell to resume)'
