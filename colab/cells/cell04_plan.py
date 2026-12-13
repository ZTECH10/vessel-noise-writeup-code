# Cell 4 - 75-s throughput test, then the pre-registered size rule; the plan is fixed once (plan.json) and reused on re-runs.
import os, sys, json, shutil, subprocess, time, datetime as dt
BASE = '/content/vessel_unseen'; KIT = f'{BASE}/kit'; OUT = f'{BASE}/out'; STORE = f'{OUT}/kaggle_store'; sys.path.insert(0, KIT)
KAGGLE = bool(os.environ.get('KAGGLE_USERNAME')); P = f'{OUT}/plan.json'
if not os.path.exists(P) and os.path.exists(f'{STORE}/plan.json'): shutil.copy(f'{STORE}/plan.json', P)
if not os.path.exists(P):
    subprocess.run([sys.executable, f'{KIT}/train.py', '--recipe', 'B2ma', '--model', 'old2', '--oldtrain', '1', '--seed', '0',
                    '--batch', '512', '--lr', '0.002', '--fixed', '65536', '--steps', '100000', '--max_seconds', '75',
                    '--holdout_vessels', f'{KIT}/data/folds.json', '--fold', '0', '--out', f'{OUT}/throughput'], check=True)
    wps = json.load(open(f'{OUT}/throughput/throughput.json'))['win_per_s']
    tr = lambda steps: steps * 512 / wps / 60
    total = lambda steps, nf: nf * (tr(steps) + 3) + 5
    if total(18750, 4) <= 120: size, fixed, steps, folds = 'full', 1200000, 18750, [0, 1, 2, 3]
    elif total(9375, 4) <= 150: size, fixed, steps, folds = 'reduced', 600000, 9375, [0, 1, 2, 3]
    else: size, fixed, steps, folds = 'reduced', 600000, 9375, [0, 1, 2]
    import torch
    plan = dict(gpu=torch.cuda.get_device_name(), win_per_s=round(wps), size=size, fixed=fixed, steps=steps, folds=folds,
                eval_every=steps // 3, projected_min=round(total(steps, len(folds))), made_utc=dt.datetime.utcnow().isoformat())
    json.dump(plan, open(P, 'w'), indent=1)
    if KAGGLE:
        import kagglesync; kagglesync.put(STORE, P, 'plan.json'); kagglesync.sync(STORE, 'plan', wait=True)
plan = json.load(open(P)); print(json.dumps(plan))
eta = dt.datetime.utcnow() + dt.timedelta(minutes=plan['projected_min'])
print(f"Plan: {plan['size']} size, folds {plan['folds']}, ~{plan['projected_min']} min for training + evaluation from now "
      f"-> projected finish {eta:%H:%M} UTC (if every fold still has to run)")
