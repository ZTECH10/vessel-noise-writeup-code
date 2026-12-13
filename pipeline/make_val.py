"""Fixed validation sets V-seen per world (DESIGN.md §6): held-out SA blocks, library clips the model trains on.
Usage: python pipeline/make_val.py <recipe> <n> <seed> <out.npz> [json overrides, e.g. '{"amb_kinds": [2]}']"""
import sys, os, json, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen import Generator

recipe, n, seed, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
ov = json.loads(sys.argv[5]) if len(sys.argv) > 5 else None
G = Generator(os.path.join(os.environ.get('WORK', 'work'), 'data', 'prep.npz'), recipe, 'val', dev, seed=seed, overrides=ov)
parts = [G.batch(4096) for _ in range((n + 4095) // 4096)]
o = {k: torch.cat([p[k] for p in parts])[:n].cpu().numpy() for k in parts[0] if k != 'fcell'}
np.savez(out, **o)
print(out, {k: v.shape for k, v in o.items()}, 'mean share %.3f' % o['share'].mean())
