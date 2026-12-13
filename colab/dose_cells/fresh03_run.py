# Fresh cell 3 - ONE cell: train D50 then D25 (F0 settings + --vessel_frac; reused if already on Kaggle), one-pass dose windows
# (F0, D50, D25 on identical inputs), dose analysis, then SAVE FIRST (zip -> browser download -> Kaggle), then print the summary.
# A progress line is printed at least every 3 min. If anything fails, whatever exists is still zipped and downloaded.
import os, sys, json, shutil, subprocess, threading, time, zipfile, importlib, torch
from google.colab import files
BASE = '/content/vessel_unseen'; KIT = f'{BASE}/kit'; OUT = f'{BASE}/out'; STORE = f'{OUT}/kaggle_store'; sys.path.insert(0, KIT)
KAGGLE = bool(os.environ.get('KAGGLE_USERNAME')); SMOKE = os.environ.get('DOSE_SMOKE') == '1'   # SMOKE: Mac CPU test only
EV = [sys.executable, f'{KIT}/eval_unseen.py']; T0 = time.time(); ST = dict(name='start', log=None, done=False)
R, SUMMARY = f'{OUT}/results_dose.json', []


def beat():
    while not ST['done']:
        time.sleep(5 if SMOKE else 180)
        if ST['done']: break
        last = ''
        if ST['log'] and os.path.exists(ST['log']):
            ls = [l for l in open(ST['log']) if l.strip()]; last = ls[-1].strip()[:140] if ls else ''
        print(f'[{(time.time() - T0) / 60:5.1f} min] {ST["name"]} running... {last}', flush=True)


def run(cmd, name, log=None, capture=False):
    ST.update(name=name, log=log); out = []
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        if capture: out.append(line)
        elif not line.startswith('{'): print(line, end='', flush=True)
    assert p.wait() == 0, f'{name} failed:\n' + ''.join(out[-30:])
    return ''.join(out)


def save(tag, paths):
    z = f'{OUT}/{tag}_{time.strftime("%Y%m%d_%H%M%S")}.zip'
    with zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED) as zf:
        for p in dict.fromkeys(paths):
            if os.path.exists(p): zf.write(p, os.path.relpath(p, OUT))
    print(f'SAVED {z} ({os.path.getsize(z) / 1e6:.1f} MB) -> browser download', flush=True)
    files.download(z)
    return z


threading.Thread(target=beat, daemon=True).start()
f0 = torch.load(f'{OUT}/runs/F0/model.pt', map_location='cpu', weights_only=False)['args']
assert f0.get('fold') == 0 and f0.get('vessel_frac', 1.0) == 1.0, 'F0 model is not the fold-0 100% model'
keep = []
try:
    for frac, name in ((0.5, 'D50'), (0.25, 'D25')):
        run_dir, pref = f'{OUT}/runs/{name}', 'd' + name[1:]; os.makedirs(run_dir, exist_ok=True)
        keep += [f'{run_dir}/model.pt', f'{run_dir}/log.txt']
        if not os.path.exists(f'{run_dir}/model.pt') and os.path.exists(f'{STORE}/{pref}_model.pt'):
            shutil.copy(f'{STORE}/{pref}_model.pt', f'{run_dir}/model.pt'); print(f'{name}: model restored from Kaggle')
        if os.path.exists(f'{run_dir}/model.pt'):
            print(f'{name}: already trained, skipping'); continue
        fixed, steps = (64, 1) if SMOKE else (f0['fixed'], f0['steps'])
        cmd = [sys.executable, f'{KIT}/train.py', '--recipe', f0['recipe'], '--model', f0['model'], '--oldtrain', str(f0['oldtrain']),
               '--seed', str(f0['seed']), '--batch', str(f0['batch']), '--lr', str(f0['lr']), '--fixed', str(fixed),
               '--steps', str(steps), '--eval_every', str(f0['eval_every']), '--val', f'{KIT}/data/val_B2.npz',
               '--holdout_vessels', f'{KIT}/data/folds.json', '--fold', '0', '--vessel_frac', str(frac),
               '--out', run_dir, '--ckpt', f'{run_dir}/ckpt.pt', '--ckpt_min', '10'] + (['--gate_val', '0'] if SMOKE else [])
        if KAGGLE: cmd += ['--kaggle_store', STORE, '--kaggle_prefix', pref, '--kaggle_min', '15']
        print(f'[{(time.time() - T0) / 60:5.1f} min] {name}: training (vessel_frac {frac}, fixed {fixed}, steps {steps})', flush=True)
        run(cmd, f'{name} training', f'{run_dir}/log.txt')
        save(f'{pref}_model', [f'{run_dir}/model.pt', f'{run_dir}/log.txt'])            # each model saved as soon as it exists
    W = [f'{OUT}/dose1_windows_{p}.npz' for p in (100, 50, 25)]; keep += W
    if not all(os.path.exists(w) for w in W):
        print(f'[{(time.time() - T0) / 60:5.1f} min] dose_build: scoring F0, D50, D25 on one set of windows', flush=True)
        run(EV + ['dose_build', '--fold', '0', '--models'] + [f'{OUT}/runs/{n}/model.pt' for n in ('F0', 'D50', 'D25')] +
            ['--fracs', '1.0', '0.5', '0.25', '--out_prefix', f'{OUT}/dose1_windows'] +
            (['--per_vessel', '2', '--gate_n', '256', '--chunk', '512'] if SMOKE else ['--per_vessel', '1000']), 'dose_build')
    keep.append(R)
    SUMMARY.append(run(EV + ['dose', '--windows'] + W + ['--out', R] + (['--boot', '200'] if SMOKE else []), 'dose', capture=True))
finally:
    ST['done'] = True
    save('dose_results', keep + [R])                                                    # SAVE before any summary
    if KAGGLE and os.path.exists(R):
        try:
            import kagglesync; importlib.reload(kagglesync)
            kagglesync.put(STORE, R, 'results_dose.json'); kagglesync.sync(STORE, 'dose results (fresh VM)', wait=True)
            print('Kaggle: results_dose.json saved')
        except BaseException as e:
            print('Kaggle save skipped:', type(e).__name__)
print(''.join(SUMMARY))
print(f'done in {(time.time() - T0) / 60:.1f} min; full results: {R}')
