# Station cell 2 - packages, GPU check, optional Kaggle (silently skipped if the KAGGLE_* secrets are not accessible).
import os, sys, subprocess, importlib.util, importlib.metadata as md, torch
BASE = '/content/vessel_unseen'; KIT = f'{BASE}/kit'; OUT = f'{BASE}/out'; STORE = f'{OUT}/kaggle_store'
os.makedirs(OUT, exist_ok=True); sys.path.insert(0, KIT)
if importlib.util.find_spec('kaggle') is None or md.version('kaggle') != '2.2.5':
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'kaggle==2.2.5', 'six'], check=True)
assert torch.cuda.is_available(), 'No GPU: Runtime > Change runtime type > T4 GPU, then run this cell again'
print('torch', torch.__version__, '| GPU', torch.cuda.get_device_name(), '| capability %d.%d' % torch.cuda.get_device_capability())
try:
    from google.colab import userdata
    _u, _k = userdata.get('KAGGLE_USERNAME'), userdata.get('KAGGLE_KEY')
except Exception:
    _u = _k = None
if _u and _k:
    os.environ['KAGGLE_USERNAME'], os.environ['KAGGLE_KEY'] = _u, _k
    try:
        import kagglesync
        found = kagglesync.init(STORE)
        print('Kaggle: on (credentials not shown);', 'restored:' if found else 'no earlier dataset;',
              sorted(f for f in os.listdir(STORE) if f != 'dataset-metadata.json'))
    except BaseException as e:
        os.environ.pop('KAGGLE_USERNAME', None); os.environ.pop('KAGGLE_KEY', None)
        print('Kaggle: off (', type(e).__name__, ')')
else:
    print('Kaggle: off (secrets not accessible) - results are saved by download only')
del _u, _k
