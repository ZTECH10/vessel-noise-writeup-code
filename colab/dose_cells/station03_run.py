# Station cell 3 - ONE cell (PREREGISTRATION_STATION.md): train R (all stations) then one leave-station-out model per group.
# After EACH model: gate + (for S_g) the group's windows scored by every model so far -> zip -> browser download at once.
# At the end, in `finally`: final all-models pass + pooled analysis, zip of all results/logs -> download BEFORE the summary.
# Heartbeat at least every 3 min. Re-run safe: finished models are skipped (also restored from Kaggle if it is on).
import os, sys, json, shutil, subprocess, threading, time, zipfile, importlib, glob
from google.colab import files
BASE = '/content/vessel_unseen'; KIT = f'{BASE}/kit'; OUT = f'{BASE}/out'; STORE = f'{OUT}/kaggle_store'; sys.path.insert(0, KIT)
import eval_station; importlib.reload(eval_station); GROUPS = eval_station.GROUPS
KAGGLE = bool(os.environ.get('KAGGLE_USERNAME')); SMOKE = os.environ.get('DOSE_SMOKE') == '1'    # SMOKE: Mac CPU test only
EVS = [sys.executable, f'{KIT}/eval_station.py']; T0 = time.time(); ST = dict(name='start', log=None, done=False)
SO = f'{OUT}/station'; os.makedirs(SO, exist_ok=True); RES = f'{SO}/results_station.json'; SUMMARY = []
MODELS = [('R', 's0', [])] + [(f'S_{g}', f's{i + 1}', GROUPS[g]['train_exclude']) for i, g in enumerate(GROUPS)]
TINY = ['--n', '512'] if SMOKE else []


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
        out.append(line)
        if not capture and not line.startswith('{'): print(line, end='', flush=True)
    assert p.wait() == 0, f'{name} failed:\n' + ''.join(out[-30:])
    return ''.join(out)


def save(tag, paths):
    z = f'{OUT}/{tag}_{time.strftime("%Y%m%d_%H%M%S")}.zip'
    with zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED) as zf:
        for p in dict.fromkeys(paths):
            if os.path.exists(p): zf.write(p, os.path.relpath(p, OUT))
    print(f'SAVED {z} ({os.path.getsize(z) / 1e6:.1f} MB) -> browser download', flush=True)
    files.download(z)


def kaggle_put(paths):
    if not KAGGLE: return
    try:
        import kagglesync; importlib.reload(kagglesync)
        for p in paths:
            if os.path.exists(p): kagglesync.put(STORE, p, os.path.basename(p))
        kagglesync.sync(STORE, 'station results', wait=True)
    except BaseException as e:
        print('Kaggle save skipped:', type(e).__name__)


threading.Thread(target=beat, daemon=True).start()
done = []
try:
    for name, pref, ex in MODELS:
        rd = f'{OUT}/runs/{name}'; os.makedirs(rd, exist_ok=True)
        if not os.path.exists(f'{rd}/model.pt') and os.path.exists(f'{STORE}/{pref}_model.pt'):
            shutil.copy(f'{STORE}/{pref}_model.pt', f'{rd}/model.pt'); print(f'{name}: model restored from Kaggle')
        new = not os.path.exists(f'{rd}/model.pt')
        if new:
            fixed, steps = (64, 1) if SMOKE else (600000, 9375)
            cmd = [sys.executable, f'{KIT}/train.py', '--recipe', 'B2ma', '--model', 'old2', '--oldtrain', '1', '--seed', '0',
                   '--batch', '512', '--lr', '0.002', '--fixed', str(fixed), '--steps', str(steps), '--eval_every', '3125',
                   '--out', rd, '--ckpt', f'{rd}/ckpt.pt', '--ckpt_min', '10'] + \
                  ([] if SMOKE else ['--val', f'{KIT}/data/val_B2.npz']) + (['--station_exclude'] + ex if ex else [])
            if KAGGLE: cmd += ['--kaggle_store', STORE, '--kaggle_prefix', pref, '--kaggle_min', '15']
            print(f'[{(time.time() - T0) / 60:5.1f} min] {name}: training (stations left out: {ex or "none"})', flush=True)
            run(cmd, f'{name} training', f'{rd}/log.txt')
        done.append(name)
        gj = f'{SO}/gate_{name}.json'
        if not os.path.exists(gj):
            run(EVS + ['gate', '--model', f'{rd}/model.pt', '--name', name, '--out', gj] +
                (['--n', '256', '--no_valb2'] if SMOKE else []), f'{name} gate')
        keep = [f'{rd}/model.pt', f'{rd}/log.txt', gj]
        if name != 'R':
            g = name[2:]; gz = f'{SO}/station_{g}.npz'
            if not os.path.exists(gz):
                run(EVS + ['group', '--group', g, '--out', gz, '--models'] + [f'{n}={OUT}/runs/{n}/model.pt' for n in done] + TINY,
                    f'{g} evaluation')
            keep.append(gz)
        if new or not os.path.exists(f'{SO}/.saved_{name}'):
            save(f'{pref}_{name}', keep); open(f'{SO}/.saved_{name}', 'w').write('ok')   # each model + its results at once
            kaggle_put([gj])
    print(f'[{(time.time() - T0) / 60:5.1f} min] final pass: every group scored by all {len(done)} models', flush=True)
    for g in GROUPS:
        fz = f'{SO}/final_{g}.npz'
        if not os.path.exists(fz):
            run(EVS + ['group', '--group', g, '--out', fz, '--seed', '20261310', '--models'] +
                [f'{n}={OUT}/runs/{n}/model.pt' for n in done] + TINY, f'final {g}')
finally:
    ST['done'] = True
    try:
        if glob.glob(f'{SO}/station_*.npz'):
            SUMMARY.append(run(EVS + ['pool', '--out', RES, '--groups'] + sorted(glob.glob(f'{SO}/station_*.npz')) +
                               ['--final'] + sorted(glob.glob(f'{SO}/final_*.npz')) + ['--gates'] + sorted(glob.glob(f'{SO}/gate_*.json')) +
                               (['--boot', '200'] if SMOKE else []), 'pool', capture=True))
    finally:
        save('station_results', [RES] + sorted(glob.glob(f'{SO}/*.json')) + sorted(glob.glob(f'{SO}/*.npz')) +
             sorted(glob.glob(f'{OUT}/runs/*/log.txt')))                                   # SAVE before any summary
        kaggle_put([RES])
print(''.join(l for l in ''.join(SUMMARY).splitlines(True) if not l.startswith('Warning')))
print(f'done in {(time.time() - T0) / 60:.1f} min; full results: {RES}')
