"""Checkpoints / logs / results to a PRIVATE Kaggle dataset <KAGGLE_USERNAME>/vessel-unseen-test (user's choice, 9 Dec).

Credentials: KAGGLE_USERNAME and KAGGLE_KEY environment variables only (the notebook sets them from Colab secrets; never printed
or written to disk). A local 'store' folder mirrors the dataset (flat file names: f0_ckpt.pt, f0_log.txt, f0_model.pt,
results_*.json); each sync copies the store to a snapshot and uploads it as a new dataset version in a background thread.
Only whitelisted names are ever stored: *_ckpt.pt, *_model.pt, *_log.txt, *.json (never SA data, bundle parts or windows).
The dataset is created private (no --public) and verified private via the API before any further upload; if it is not private,
or privacy cannot be verified, uploads stop (training continues locally).
"""
import os, re, json, time, shutil, threading

SLUG = 'vessel-unseen-test'
_OK = re.compile(r'^([fds]\d+_(ckpt\.pt|model\.pt|log\.txt)|[A-Za-z0-9_.-]+\.json)$')
_state = dict(verified=False, thread=None, last=0.0, api=None)


def dataset_id():
    return os.environ['KAGGLE_USERNAME'] + '/' + SLUG


def _api():
    if _state['api'] is None:
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi(); api.authenticate(); _state['api'] = api
    return _state['api']


def _find():
    for d in _api().dataset_list(mine=True, search=SLUG) or []:
        if d is not None and d.ref == dataset_id():
            return d
    return None


def verify_private(wait_s=180):
    t0 = time.time()
    while True:
        d = _find()
        if d is not None:
            if not d.is_private:
                _state['verified'] = False
                raise SystemExit(f'ABORT: Kaggle dataset {dataset_id()} is NOT private; no further uploads')
            _state['verified'] = True; return True
        if time.time() - t0 > wait_s:
            print('WARNING: could not verify the Kaggle dataset is private yet; uploads paused', flush=True); return False
        time.sleep(15)


def init(store):
    """Fresh VM or first run: download the dataset (if it exists) into the store. Returns True if it exists."""
    os.makedirs(store, exist_ok=True)
    meta = dict(title=SLUG, id=dataset_id(), licenses=[dict(name='other')])
    json.dump(meta, open(os.path.join(store, 'dataset-metadata.json'), 'w'))
    if _find() is None:
        return False
    verify_private()
    _api().dataset_download_files(dataset_id(), path=store, unzip=True, quiet=True, force=True)
    for f in os.listdir(store):                         # drop anything unexpected
        if f != 'dataset-metadata.json' and not _OK.match(f):
            p = os.path.join(store, f); shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)
    return True


def put(store, local, name):
    assert _OK.match(name), f'refusing to store {name}'
    tmp = os.path.join(store, name + '.tmp'); shutil.copy2(local, tmp); os.replace(tmp, os.path.join(store, name))


def drop(store, name):
    p = os.path.join(store, name)
    if os.path.exists(p): os.remove(p)


def _upload(snap, message):
    try:
        api = _api()
        if _find() is None:                               # first save: create (private by default; public=False)
            api.dataset_create_new(snap, public=False, quiet=True, convert_to_csv=False, dir_mode='skip')
            verify_private()
        elif _state['verified'] or verify_private(wait_s=0):
            for k in range(5):
                try:
                    api.dataset_create_version(snap, message, quiet=True, convert_to_csv=False, dir_mode='skip'); break
                except Exception as e:
                    print('Kaggle version attempt %d failed: %s' % (k + 1, type(e).__name__), flush=True); time.sleep(60)
        print('Kaggle sync done: %s' % message, flush=True)
    except SystemExit as e:
        print(str(e), flush=True)
    except Exception as e:
        print('Kaggle sync failed (continuing; local copy kept): %s' % type(e).__name__, flush=True)
    finally:
        shutil.rmtree(snap, ignore_errors=True)


def sync(store, message, min_interval_s=900, wait=False):
    """Upload the store as a new version: at most every min_interval_s unless wait=True (fold end); never two at once."""
    th = _state['thread']
    if th is not None and th.is_alive():
        if not wait: return False
        th.join()
    if not wait and time.time() - _state['last'] < min_interval_s: return False
    names = [f for f in os.listdir(store) if f == 'dataset-metadata.json' or _OK.match(f)]
    snap = store.rstrip('/') + '_snap_%d' % int(time.time())
    os.makedirs(snap)
    for f in names: shutil.copy2(os.path.join(store, f), os.path.join(snap, f))
    _state['last'] = time.time()
    th = threading.Thread(target=_upload, args=(snap, message), daemon=False); th.start(); _state['thread'] = th
    if wait: th.join()
    return True


def wait():
    th = _state['thread']
    if th is not None: th.join()
