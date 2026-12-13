"""Download Global Fishing Watch AIS vessel presence around each South African station (pre-registered in PREREG_GFW.md).

Dataset public-global-presence:latest (v5.0, 2012-01-01 onward), 4Wings report API, HOURLY, spatial resolution HIGH (0.01°),
group-by FLAG (vessel-id grouping is unavailable at the API; PREREG_GFW.md amendment 1). One 25-km half-width box per station
(Saldanha: the union of the boxes around both candidate coordinates). Only dates on which the station's recorders have at least
one observed minute (export clock date) are pulled, plus one day either side, in requests of at most 31 days.
Every raw response is cached under data/gfw_cache/ (git-ignored); a rerun reads the cache and downloads nothing.
Then writes data/gfw_cache/hourly_cells.parquet: one row per station x UTC hour x 0.01° cell (flags summed), columns
station, time, lat, lon, vessels. Data: Global Fishing Watch, CC BY-NC 4.0.

Usage: python scripts/50_gfw_presence.py --data $SA
"""
import argparse, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import gfw_api as g
from wu.realwin import iter_recorders

HALF_KM = 25.0
MAX_DAYS = 31


def station_table(data_dir):
    S = pd.read_csv(os.path.join(data_dir, 'stations.csv'))
    S['code'] = S.site.str.extract(r'^(\d+)').astype(int)
    return S.set_index('code')


def region(row):
    pts = [(row.latitude_candidate, row.longitude_candidate)]
    if pd.notna(row.latitude_alternative): pts.append((row.latitude_alternative, row.longitude_alternative))
    rings = [g.box(la, lo, HALF_KM)['coordinates'][0] for la, lo in pts]
    xs = [p[0] for r in rings for p in r]; ys = [p[1] for r in rings for p in r]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    return {'type': 'Polygon', 'coordinates': [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]]}


def recorded_dates(data_dir):
    """Export-clock dates with >= 1 observed minute, per station code."""
    out = {}
    for gr in iter_recorders(data_dir):
        obs = np.isfinite(gr['X'][:, 0]) & ~gr['bad']
        t = gr['t0'] + pd.to_timedelta(np.nonzero(obs)[0], unit='min')
        code = int(gr['station'][:2])
        out.setdefault(code, set()).update(pd.DatetimeIndex(t).normalize().unique())
        print(f"  {gr['station']} {gr['recorder'][:34]}: {obs.sum()} observed minutes", flush=True)
    return out


def runs(dates):
    """Contiguous [d0, d1) runs of dates (with one day margin either side), split into <= MAX_DAYS requests."""
    d = sorted({x + pd.Timedelta(days=k) for x in dates for k in (-1, 0, 1)})
    out, s, prev = [], d[0], d[0]
    for x in d[1:] + [None]:
        if x is None or x - prev > pd.Timedelta(days=1):
            a = s
            while a <= prev:
                b = min(a + pd.Timedelta(days=MAX_DAYS), prev + pd.Timedelta(days=1)); out.append((a, b)); a = b
            if x is not None: s = x
        if x is not None: prev = x
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--data', required=True); a = ap.parse_args()
    S = station_table(a.data)
    meta = g.get('meta_dataset_presence', '/datasets/public-global-presence:latest')
    cov0, cov1 = pd.Timestamp(meta['startDate'][:10]), pd.Timestamp(meta['endDate'][:10])
    print('dataset', meta['id'], 'coverage', cov0.date(), 'to', cov1.date())
    D = recorded_dates(a.data)
    frames = []
    for code, dates in sorted(D.items()):
        row = S.loc[code]; geo = region(row)
        dates = {d for d in dates if cov0 <= d < cov1}
        rr = runs(dates); print(f'station {code} {row.site_name}: {len(dates)} recorded dates -> {len(rr)} requests', flush=True)
        for d0, d1 in rr:
            d1 = min(d1, cov1)
            key = f'presence_hourly_flag_st{code:02d}_{d0:%Y%m%d}_{d1:%Y%m%d}'
            js = g.report(key, geo, f'{d0:%Y-%m-%d}', f'{d1:%Y-%m-%d}', temporal='HOURLY', group_by='FLAG')
            r = pd.DataFrame(g.rows(js))
            if len(r):
                r = r.groupby(['date', 'lat', 'lon'], as_index=False).vesselIDs.sum()
                r['station'] = code; frames.append(r)
    H = pd.concat(frames, ignore_index=True)
    H['time'] = pd.to_datetime(H.pop('date'), format='%Y-%m-%d %H:%M')
    H = H.rename(columns={'vesselIDs': 'vessels'}).drop_duplicates(['station', 'time', 'lat', 'lon'])
    H = H[['station', 'time', 'lat', 'lon', 'vessels']].sort_values(['station', 'time']).reset_index(drop=True)
    H.to_parquet(os.path.join(g.CACHE, 'hourly_cells.parquet'), index=False)
    print(H.groupby('station').agg(rows=('vessels', 'size'), hours=('time', 'nunique'), vessel_hours=('vessels', 'sum')).to_string())


if __name__ == '__main__':
    main()
