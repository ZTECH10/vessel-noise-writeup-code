"""Minimal Global Fishing Watch 4Wings client (standard library only).

The token is read from ~/.gfw_token.env (line GFW_TOKEN=...) and sent only as an Authorization: Bearer header to
gateway.api.globalfishingwatch.org. It is never printed, logged, written or put in a URL. Every raw response is cached
gzip-compressed under data/gfw_cache/ (git-ignored) and a cached response is never fetched again.
Data: Global Fishing Watch, CC BY-NC 4.0.
"""
import gzip, json, math, os, time, urllib.error, urllib.parse, urllib.request

BASE = 'https://gateway.api.globalfishingwatch.org/v3'
CACHE = os.path.join(os.path.dirname(__file__), '..', 'data', 'gfw_cache')
UA = 'research-writeup/1.0'


def _token():
    with open(os.path.expanduser('~/.gfw_token.env')) as f:
        for line in f:
            if line.startswith('GFW_TOKEN='):
                return line.split('=', 1)[1].strip().strip('"').strip("'")
    raise RuntimeError('GFW_TOKEN not found in ~/.gfw_token.env')


def box(lat, lon, half_km):
    """Square GeoJSON polygon of half-width half_km around (lat, lon)."""
    dlat = half_km / 110.574; dlon = half_km / (111.320 * math.cos(math.radians(lat)))
    ring = [[lon - dlon, lat - dlat], [lon + dlon, lat - dlat], [lon + dlon, lat + dlat], [lon - dlon, lat + dlat], [lon - dlon, lat - dlat]]
    return {'type': 'Polygon', 'coordinates': [[[round(x, 6), round(y, 6)] for x, y in ring]]}


def _request(method, path, params=None, body=None, timeout=600):
    url = BASE + path + ('?' + urllib.parse.urlencode(params, safe='[],:') if params else '')
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={'Authorization': 'Bearer ' + _token(), 'User-Agent': UA,
                                          'Content-Type': 'application/json', 'Accept': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, r.read()


def report(key, geojson, d0, d1, temporal='DAILY', group_by='VESSEL_ID', dataset='public-global-presence:latest',
           sleep=3.0, retries=6):
    """4Wings report for one polygon and date range [d0, d1) (GFW's end date is exclusive). Cached by key."""
    os.makedirs(CACHE, exist_ok=True)
    fn = os.path.join(CACHE, key + '.json.gz')
    if os.path.exists(fn):
        with gzip.open(fn, 'rt') as f: return json.load(f)
    params = {'spatial-resolution': 'HIGH', 'temporal-resolution': temporal, 'datasets[0]': dataset,
              'date-range': f'{d0},{d1}', 'format': 'JSON', 'group-by': group_by}
    wait = 20
    for k in range(retries):
        try:
            st, raw = _request('POST', '/4wings/report', params, {'geojson': geojson})
            js = json.loads(raw)
            with gzip.open(fn + '.tmp', 'wt') as f: json.dump(js, f)
            os.replace(fn + '.tmp', fn)
            time.sleep(sleep)
            return js
        except urllib.error.HTTPError as e:
            msg = e.read()[:300].decode('utf8', 'replace')
            if e.code in (429, 500, 502, 503, 504, 524) and k < retries - 1:
                print(f'  HTTP {e.code} on {key}; retry in {wait}s', flush=True); time.sleep(wait); wait = min(wait * 2, 600); continue
            raise RuntimeError(f'HTTP {e.code} on {key}: {msg}') from None
        except (urllib.error.URLError, TimeoutError) as e:
            if k < retries - 1:
                print(f'  {type(e).__name__} on {key}; retry in {wait}s', flush=True); time.sleep(wait); wait = min(wait * 2, 600); continue
            raise


def get(key, path, params=None):
    os.makedirs(CACHE, exist_ok=True)
    fn = os.path.join(CACHE, key + '.json.gz')
    if os.path.exists(fn):
        with gzip.open(fn, 'rt') as f: return json.load(f)
    st, raw = _request('GET', path, params)
    js = json.loads(raw)
    with gzip.open(fn, 'wt') as f: json.dump(js, f)
    return js


def rows(js):
    """Flatten a 4Wings JSON report into a list of dicts (one per vessel x cell x time step)."""
    out = []
    for entry in js.get('entries', []):
        for ds, lst in entry.items():
            out.extend(lst or [])
    return out
