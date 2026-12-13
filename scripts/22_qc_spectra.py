"""Measurement and quality control per recorder, and its percentile spectra.

Per station and recorder unit: released rows, rows whose duration differs from 60 s and rows shorter than 55 s (both kept, as in
inference), MinRes_ERROR rows and rows with a band outside 20–160 dB (masked: their minute is "bad" and no window may contain
it), repeated minutes (first kept), the sample-rate token (an unverified filename token, per the data dictionary), bands blanked
above Nyquist, the recording schedule (minutes of the hour that hold data), the stations a unit also served, and the minutes
used. Percentile spectra: per band, L5 / L50 / L95 (levels exceeded 95%, 50% and 5% of the time) of the usable minutes, in dB
re an unknown reference (uncalibrated export convention).
Usage: python scripts/22_qc_spectra.py --data $SA      Output: results/qc_recorders.csv, results/percentile_spectra.json
"""
import argparse, glob, json, os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from wu.sa_lib import COLS
from wu.realwin import NYQ_BANDS

ap = argparse.ArgumentParser(); ap.add_argument('--data', required=True); a = ap.parse_args()
rows, spec = [], {}
for f in sorted(glob.glob(a.data.rstrip('/') + '/acoustics/*.parquet')):
    st = os.path.basename(f)[:-8]
    d = pd.read_parquet(f, columns=['recorder', 'sample_rate_hz', 'file_kind', 't', 'dur'] + COLS)
    for rec, g in d.groupby('recorder'):
        g = g.copy(); g['m'] = g.t.dt.floor('min')
        dup = int(g.m.duplicated().sum())
        u = g.sort_values('t').drop_duplicates('m', keep='first')
        err = u.file_kind != 'MinRes'; rng_bad = (u[COLS] < 20).any(axis=1) | (u[COLS] > 160).any(axis=1)
        ok = ~err & ~rng_bad
        def classify(mins):
            occ = np.bincount(mins, minlength=60) / max(len(mins), 1) * 60; on = occ > 0.5
            if on.all(): return 'continuous'
            if on[:5].all() and on[20:25].all() and on[40:45].all() and not on[5:20].any(): return '5 on / 15 off'
            if on[:5].all() and on[10:15].all() and not on[5:10].any(): return '5 on / 5 off'
            if on[:13].all() and not on[13:].any(): return '13 on / 47 off'
            if on[:15].all() and not on[15:].any(): return '15 on / 45 off'
            return 'mixed'
        mm = u.m[ok]
        sched = classify(mm.dt.minute.to_numpy())
        if sched == 'mixed':
            sched = '; '.join(f'{y}: {classify(g2.dt.minute.to_numpy())}' for y, g2 in mm.groupby(mm.dt.year))
        # 24 h on / 24 h off: share of calendar days in span with data
        days = u.m[ok].dt.normalize().nunique(); span = (u.m.max().normalize() - u.m.min().normalize()).days + 1
        rate = int(g.sample_rate_hz.iloc[0]); nyq = NYQ_BANDS.get(rate, [])
        X = u.loc[ok, COLS].to_numpy(np.float64).copy()
        if nyq: X[:, nyq] = np.nan
        spec[f'{st} | {rec}'] = {q: np.nanpercentile(X, p, axis=0).tolist() if len(X) else None for q, p in (('L95', 5), ('L50', 50), ('L5', 95))}
        rows.append(dict(station=st, recorder=rec, sample_rate_token_hz=rate, rows=int(len(g)), rows_dur_not_60=int((g.dur != 60).sum()),
                         rows_dur_lt_55=int((g.dur < 55).sum()), repeated_minutes=dup, minres_error_rows=int(err.sum()),
                         rows_band_out_of_range=int((rng_bad & ~err).sum()), bands_blanked_above_nyquist=';'.join(COLS[i][4:] for i in nyq),
                         schedule=sched, day_coverage=round(days / span, 2), days_with_data=int(days), calendar_days_spanned=int(span), minutes_usable=int(ok.sum()),
                         first=str(u.m.min().date()), last=str(u.m.max().date())))
    del d
Q = pd.DataFrame(rows)
both = Q.groupby('recorder').station.apply(lambda s: ';'.join(sorted(s)))
Q['unit_also_at'] = [';'.join(x for x in both[r].split(';') if x != s) for s, r in zip(Q.station, Q.recorder)]
Q.to_csv('results/qc_recorders.csv', index=False)
json.dump(dict(bands=[c[4:] for c in COLS], note='dB re unknown reference (uncalibrated export convention); L5 exceeded 5% of the time',
               recorders=spec), open('results/percentile_spectra.json', 'w'), indent=1)
print(Q.drop(columns=['first', 'last']).to_string(index=False))
print('totals', Q[['rows', 'rows_dur_not_60', 'rows_dur_lt_55', 'repeated_minutes', 'minres_error_rows', 'rows_band_out_of_range', 'minutes_usable']].sum().to_dict())
