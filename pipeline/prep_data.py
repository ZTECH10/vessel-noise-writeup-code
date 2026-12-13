"""Build compact training inputs (DESIGN.md §5, §6).

SA: observed rows (dB, float32) + a per-recorder clock-minute -> row map (-1 = gap), so a 15-clock-minute window with its
real gaps is just map[s:s+15]. Time is cut into 9-day blocks per recorder; ~15% of blocks (seeded) are validation,
and station 10 (Sea Point) is validation only. A window must lie inside one block.
VTUAD: exact notebook minute-band energies of all 525 strict clips, each scaled to unit total energy (gain is discarded
anyway, S17), padded to 37 minutes.
Output: work/data/prep.npz
"""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
WORK = os.environ.get('WORK', 'work')
SA = os.environ.get('SA', 'data/inputs/South_African_Real_Acoustics')
from sa_lib import COLS
import glob

BLOCK = 9 * 1440
VAL_FRAC = 0.15
VAL_STATIONS = {'10_Sea_Point'}
# withheld-day estimate per station from work/withheld.py (fact 2 / OQ9)
WITHHELD = {'01_Richards_Bay': 279, '02_Durban': 9, '03_Cape_Recife': 0, '04_Bird_Island': 9, '05_St_Croix_Island': 99,
            '06_Riy_Banks': 18, '07_St_Francis': 216, '09_Fish_Hoek': 36, '10_Sea_Point': 0, '13_Saldhana_Bay': 27}


def main():
    rng = np.random.default_rng(20261122)
    rows, maps, rec_meta = [], [], []
    row_off = 0
    for f in sorted(glob.glob(os.path.join(SA, 'acoustics', '*.parquet'))):
        st = f.split('/')[-1][:-8]
        d = pd.read_parquet(f, columns=['recorder', 't', 'file_kind'] + COLS)
        for rec, g in d.groupby('recorder'):
            g = g.copy()
            g['m'] = g.t.dt.floor('min')
            g = g.sort_values('t').drop_duplicates('m', keep='first')
            X = g[COLS].to_numpy(np.float32)
            bad = ((g.file_kind != 'MinRes') | (g[COLS] < 20).any(axis=1) | (g[COLS] > 160).any(axis=1)).to_numpy()
            t0 = g.m.min()
            mi = ((g.m - t0).dt.total_seconds() // 60).astype(np.int64).to_numpy()
            mp = np.full(mi.max() + 1, -1, np.int64)
            mp[mi] = row_off + np.arange(len(g))
            rows.append(X)
            maps.append(mp)
            # block split
            nb = int(np.ceil(len(mp) / BLOCK))
            isval = np.zeros(nb, bool)
            if st in VAL_STATIONS:
                isval[:] = True
            else:
                # choose validation blocks only among blocks holding >= 1 day of rows
                filled = np.nonzero(np.bincount(mi // BLOCK, minlength=nb) >= 1440)[0]
                if len(filled) >= 3:
                    k = max(1, int(round(VAL_FRAC * len(filled))))
                    isval[rng.choice(filled, k, replace=False)] = True
            rec_meta.append(dict(station=st, recorder=rec, t0=str(t0), n_rows=len(g), n_clock=len(mp),
                                 is12k=int('12000' in rec), bad=bad, isval=isval, row_off=row_off))
            row_off += len(g)
    R = np.concatenate(rows)
    BAD = np.concatenate([m['bad'] for m in rec_meta])
    # valid starts per (split, min_obs) in global map coordinates
    map_off, starts = 0, {}
    for key in [(s, k) for s in ('train', 'val') for k in (5, 10)]:
        starts[key] = []
    rec_of_start = {k: [] for k in starts}
    for ri, (m, mp) in enumerate(zip(rec_meta, maps)):
        obs = (mp >= 0).astype(np.int32)
        badm = np.zeros(len(mp), np.int32)
        badm[mp >= 0] = BAD[mp[mp >= 0]]
        if len(mp) >= 15:
            c = np.convolve(obs, np.ones(15, int), 'valid')
            cb = np.convolve(badm, np.ones(15, int), 'valid')
            s = np.arange(len(c))
            same_block = (s // BLOCK) == ((s + 14) // BLOCK)
            val = m['isval'][s // BLOCK]
            for (split, k) in starts:
                ok = (c >= k) & (cb == 0) & same_block & (val == (split == 'val'))
                starts[(split, k)].append(s[ok] + map_off)
                rec_of_start[(split, k)].append(np.full(ok.sum(), ri, np.int32))
        m['map_off'] = map_off
        map_off += len(mp)
    MAP = np.concatenate(maps)
    out = dict(rows=R, map=MAP)
    for (split, k) in starts:
        out[f'starts_{split}_{k}'] = np.concatenate(starts[(split, k)])
        out[f'startrec_{split}_{k}'] = np.concatenate(rec_of_start[(split, k)])
    stations = sorted({m['station'] for m in rec_meta})
    out['rec_station'] = np.array([stations.index(m['station']) for m in rec_meta], np.int32)
    out['rec_is12k'] = np.array([m['is12k'] for m in rec_meta], np.int32)
    out['stations'] = np.array(stations)
    out['recorders'] = np.array([m['recorder'] for m in rec_meta])
    released = np.array([sum(m['n_rows'] for m in rec_meta if m['station'] == s) for s in stations], float)
    withheld = np.array([WITHHELD[s] for s in stations], float)
    nst = len(stations)
    out['w_station_A'] = 0.5 * withheld / withheld.sum() + 0.25 / nst + 0.25 * released / released.sum()
    out['w_station_B'] = released / released.sum()

    # ---- VTUAD library
    z = np.load(os.path.join(WORK, 'vtuad_strict_bands.npz'))
    idx = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'vtuad_index.csv'))
    folder = idx.key.str.split('/').str[0]
    kind = np.where(folder == 'background', 2, np.where(idx.label == 'background', 1, 0))  # 0 typed, 1 type-0, 2 ambient
    LMAX = 37
    lib = np.zeros((len(idx), LMAX, 25), np.float32)
    lens = np.zeros(len(idx), np.int32)
    for i, k in enumerate(idx.key):
        M = z[k + '|seg'].reshape(-1, 30, 25).mean(1)
        M = M / M.sum()
        lib[i, :len(M)] = M
        lens[i] = len(M)
    out.update(lib=lib, lib_len=lens, lib_kind=kind.astype(np.int32), lib_key=idx.key.to_numpy().astype(str),
               lib_hull=idx.hull_id.fillna('none').to_numpy().astype(str))
    np.savez(os.path.join(WORK, 'data', 'prep.npz'), **out)

    # report
    print('rows', R.shape, 'map', MAP.shape, 'recorders', len(rec_meta))
    for k in starts:
        print('starts', k, len(out[f'starts_{k[0]}_{k[1]}']))
    print(pd.DataFrame(dict(station=stations, w_A=out['w_station_A'].round(3), w_B=out['w_station_B'].round(3))).to_string())
    print('lib kinds', np.bincount(kind), 'lens', lens.min(), lens.max())
    vs = out['startrec_val_5']
    print('val starts by station (min_obs 5):', {stations[s]: int((out['rec_station'][vs] == i).sum()) for i, s in enumerate(range(nst))})


if __name__ == '__main__':
    import os
    os.makedirs(os.path.join(WORK, 'data'), exist_ok=True)
    main()
