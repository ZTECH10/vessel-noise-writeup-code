# Cell 2 - packages and GPU check. Kaggle client pinned (2.2.5 + six); torch/numpy = Colab's (vessel-fresh used torch 2.15).
import os, sys, subprocess, importlib.util, importlib.metadata as md, torch, numpy
BASE = '/content/vessel_unseen'; KIT = f'{BASE}/kit'; OUT = f'{BASE}/out'; STORE = f'{OUT}/kaggle_store'
os.makedirs(OUT, exist_ok=True); sys.path.insert(0, KIT)
if importlib.util.find_spec('kaggle') is None or md.version('kaggle') != '2.2.5':
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'kaggle==2.2.5', 'six'], check=True)
assert torch.__version__.split('.')[0] == '2', f'torch {torch.__version__}: expected major version 2'
assert torch.cuda.is_available(), 'No GPU: Runtime > Change runtime type > GPU (T4 or L4), then Run all again'
cc = torch.cuda.get_device_capability()
print('torch', torch.__version__, '| numpy', numpy.__version__, '| kaggle', md.version('kaggle'))
print('GPU', torch.cuda.get_device_name(), 'compute capability %d.%d ->' % cc,
      'bf16 autocast (G3 path)' if cc[0] >= 8 else 'fp16 autocast + GradScaler (T4 path)')
