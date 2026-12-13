"""CPU and Apple-GPU (MPS) give the same predictions: the eight models on the first 4,096 held-out windows, both devices.
Usage: python scripts/07_device_check.py --val data/val_B2.npz --runs <8 run dirs>   Output: results/device_check.json
"""
import argparse, json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from wu.model import build, predict
torch.set_num_threads(int(os.environ.get('NT', 2)))
ap = argparse.ArgumentParser(); ap.add_argument('--val', required=True); ap.add_argument('--runs', nargs='+', required=True)
ap.add_argument('--n', type=int, default=4096); a = ap.parse_args()
X = torch.from_numpy(np.load(a.val)['dB'][:a.n].astype(np.float32))
res = {}
for dev in ('cpu', 'mps'):
    S, P = [], []
    for r in a.runs:
        ck = torch.load(os.path.join(r, 'model.pt'), map_location='cpu', weights_only=False)
        m = build(ck['args']['model']); m.load_state_dict(ck['model']); m.eval().to(dev)
        with torch.no_grad(): s, p = predict(m, X.to(dev))[:2]
        S.append(s.float().cpu().numpy()); P.append(p.float().cpu().numpy())
    res[dev] = (np.mean(S, 0), np.mean(P, 0))
out = dict(n=a.n, models=len(a.runs), max_abs_diff_share=float(np.abs(res['cpu'][0] - res['mps'][0]).max()),
           max_abs_diff_evidence=float(np.abs(res['cpu'][1] - res['mps'][1]).max()))
json.dump(out, open('results/device_check.json', 'w'), indent=1); print(out)
