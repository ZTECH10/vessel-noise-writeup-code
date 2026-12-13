"""Inference runtime and peak memory of the eight-model ensemble, one device per process (the rules ask for inference runtime,
peak memory and model size). Times the eight models on the first N held-out windows after one warm-up pass; peak memory is the
process's maximum resident set size (ru_maxrss, bytes on macOS; excludes Metal GPU buffers) and, on the Apple GPU, the
Metal driver's allocated memory after the run (torch.mps.driver_allocated_memory). MB = 10^6 bytes. Light: NT threads (default 2), batch = N.
Usage: python scripts/34_runtime_memory.py --val work/data/val_B2.npz --runs <8 run dirs> --device cpu|mps
Output: results/runtime_<device>.json; with --merge, results/runtime_memory.json from both device files.
"""
import argparse, glob, json, os, resource, sys, time
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('--val'); ap.add_argument('--runs', nargs='+'); ap.add_argument('--device', default='cpu')
ap.add_argument('--n', type=int, default=4096); ap.add_argument('--merge', action='store_true'); a = ap.parse_args()
if a.merge:
    R = {d: json.load(open(f'results/runtime_{d}.json')) for d in ('cpu', 'mps') if os.path.exists(f'results/runtime_{d}.json')}
    log = open('results/infer_real.log').read().splitlines()[-1]   # "saved 131500 windows ... in 1056s"
    R['real_inference_log_last_line'] = log
    json.dump(R, open('results/runtime_memory.json', 'w'), indent=1); print(json.dumps(R, indent=1)); sys.exit()
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from wu.model import build, predict
torch.set_num_threads(int(os.environ.get('NT', 2)))
X = torch.from_numpy(np.load(a.val)['dB'][:a.n].astype(np.float32))
models, sizes, nparam = [], [], []
for r in a.runs:
    f = os.path.join(r, 'model.pt'); ck = torch.load(f, map_location='cpu', weights_only=False)
    m = build(ck['args']['model']); m.load_state_dict(ck['model']); m.eval().to(a.device); models.append(m)
    sizes.append(os.path.getsize(f) / 1e6); nparam.append(sum(p.numel() for p in m.parameters()))
sync = (lambda: torch.mps.synchronize()) if a.device == 'mps' else (lambda: None)
with torch.no_grad():
    Xd = X.to(a.device)
    for m in models: predict(m, Xd[:256])
    sync(); t = time.perf_counter()
    for m in models: s = predict(m, Xd)[0]
    sync(); dt = time.perf_counter() - t
gpu_mb = torch.mps.driver_allocated_memory() / 1e6 if a.device == 'mps' else None
rss_b = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss   # bytes on macOS
out = dict(device=a.device, threads=torch.get_num_threads(), torch=torch.__version__, n_windows=a.n, models=len(models),
           seconds=dt, windows_per_s_ensemble=a.n / dt, peak_rss_mb=rss_b / 2 ** 20, peak_process_rss_MB_decimal=rss_b / 1e6, gpu_driver_allocated_MB=gpu_mb,
           model_file_mb=sizes, parameters=nparam)
json.dump(out, open(f'results/runtime_{a.device}.json', 'w'), indent=1); print(out)
