# Cell 3 - Kaggle credentials from Colab secrets (env vars only; never printed or saved), restore earlier work if any.
import os, sys
from google.colab import userdata
BASE = '/content/vessel_unseen'; KIT = f'{BASE}/kit'; OUT = f'{BASE}/out'; STORE = f'{OUT}/kaggle_store'
sys.path.insert(0, KIT)

def secret(*names):
    for n in names:
        try:
            v = userdata.get(n)
            if v: return v
        except Exception:
            pass

user, key = secret('KAGGLE_USERNAME', 'KAGGLE_USER'), secret('KAGGLE_KEY', 'KAGGLE_API_KEY')
if user and key:
    os.environ['KAGGLE_USERNAME'], os.environ['KAGGLE_KEY'] = user, key
    import kagglesync
    found = kagglesync.init(STORE)                    # downloads the private dataset if it exists (verifies it is private)
    print('Kaggle: credentials loaded (not shown);', 'earlier work restored:' if found else 'no earlier work yet;',
          sorted(f for f in os.listdir(STORE) if f != 'dataset-metadata.json'))
else:
    print('Kaggle secrets KAGGLE_USERNAME / KAGGLE_KEY not found: continuing with local copies only')
del user, key
