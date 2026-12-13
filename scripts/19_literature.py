"""R11 Literature comparison at St Francis. Schoeman, Erbe & Plon (2022, J. Mar. Sci. Eng. 10:746) detected vessels in 11–28% of
their acoustic samples at St Francis / Algoa Bay, 2015–2018. Our St Francis recorder (SM2M) spans 2015-04 to 2018-02; that it is
the same deployment is not verified. Units differ: their unit is a recording sample with a vessel detected by an analyst/detector;
ours are clock hours with at least one observed minute in a window, and 15-minute windows.

Pre-registered (CHANGELOG.md, R11): event-hour fraction < 11% → consistent with the model missing most natural vessel activity.
Usage: python scripts/19_literature.py      Output: results/literature.json
"""
import json
import numpy as np, pandas as pd

D = pd.read_parquet('results/real_windows_G3.parquet')
F = pd.read_parquet('results/window_features.parquet', columns=['station', 'recorder', 't_start', 'proxy'])
D = D.merge(F, on=['station', 'recorder', 't_start']); D['ev'] = D.evidence > .5
S = D[D.station == '07_St_Francis'].copy(); S['hour'] = S.t_start.dt.floor('h')


def frac(g):
    h = g.groupby('hour').agg(ev=('ev', 'any'), px=('proxy', 'any'))
    return dict(recorded_hours=int(len(h)), hours_with_event=float(h.ev.mean()), hours_with_proxy=float(h.px.mean()),
                windows=int(len(g)), windows_with_event=float(g.ev.mean()), windows_with_proxy=float(g.proxy.mean()))


out = dict(reference='Schoeman, Erbe & Plon 2022, J. Mar. Sci. Eng. 10(6):746, doi:10.3390/jmse10060746: vessels in 11-28% of samples, St Francis / Algoa Bay, 2015-2018',
           unit_note='their unit: an acoustic sample with a detected vessel; ours: a clock hour with >= 1 observed minute in a window, or a 15-minute window',
           span=[str(S.t_start.min()), str(S.t_start.max())], all=frac(S), by_year={int(y): frac(g) for y, g in S.groupby(S.t_start.dt.year)})
json.dump(out, open('results/literature.json', 'w'), indent=1); print(json.dumps(out, indent=1))
