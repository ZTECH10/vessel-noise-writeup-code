"""Model-free features of every real window, one recorder at a time (shared input for the round-2 checks R2, R3, R7, R8, R10–R12).

Per window (same windows as scripts/01_infer_real.py; the alignment with results/real_windows_G3.parquet is asserted):
  proxy        >= 2 consecutive observed minutes > 3 dB above the window's median broadband level (fresh DESIGN fact 6)
  loud_pos     position (0–14) of the loudest broadband minute; loud_moh its minute of the hour
  spike        an isolated spike: one minute > 20 dB above the window median whose neighbours are not
  lf_frac      share of window energy (observed cells) below 200 Hz (bands 31.6–158.5 Hz)
  e_b00..e_b24 each band's share of window energy;  x_b00..x_b24 each band's excess (max − median over minutes, dB)
Per recorder and clock hour (all observed minutes, not only windows): mean 31.6 Hz level (energy mean, dB) and minutes.
Bands above Nyquist are blanked for 12 kHz units, as in inference.
Usage: python scripts/09b_window_features.py --data $SA
Output: results/window_features.parquet, results/hourly_316.parquet (both derived from South African levels: not shipped)
"""
import argparse, os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from wu.realwin import iter_recorders, window_keep, stack, broadband, proxy, blank_above_nyquist

ap = argparse.ArgumentParser(); ap.add_argument('--data', required=True); a = ap.parse_args()
D = pd.read_parquet('results/real_windows_G3.parquet')
rows, hours = [], []
for gr in iter_recorders(a.data):
    keep = window_keep(gr['X'], gr['bad'])
    ts = gr['t0'] + pd.to_timedelta(keep, unit='min')
    k = (D.station == gr['station']) & (D.recorder == gr['recorder'])
    assert np.array_equal(np.sort(D.loc[k, 't_start'].to_numpy()), np.sort(ts.to_numpy())), (gr['station'], gr['recorder'])
    W = blank_above_nyquist(stack(gr['X'], keep), gr['recorder'])
    L = broadband(W); med = np.nanmedian(L, 1, keepdims=True)
    pos = np.nanargmax(np.where(np.isfinite(L), L, -np.inf), 1)
    up20 = np.nan_to_num(L - med, nan=-99) > 20
    nb = np.zeros_like(up20)
    nb[:, 1:] |= up20[:, :-1]; nb[:, :-1] |= up20[:, 1:]
    spike = (up20 & ~nb).any(1)
    E = np.where(np.isfinite(W), 10 ** (W.astype(np.float64) / 10), 0.0)
    tot = E.sum((1, 2)); eb = E.sum(1) / np.maximum(tot, 1e-30)[:, None]
    with np.errstate(all='ignore'):
        xb = np.nanmax(W, 1) - np.nanmedian(W, 1)
    f = pd.DataFrame(dict(station=gr['station'], recorder=gr['recorder'], t_start=ts, proxy=proxy(W), loud_pos=pos,
                          loud_moh=((ts.minute.to_numpy() + pos) % 60), spike=spike, lf_frac=eb[:, :9].sum(1)))
    f = pd.concat([f, pd.DataFrame(eb.astype(np.float32), columns=[f'e_b{i:02d}' for i in range(25)]),
                   pd.DataFrame(xb.astype(np.float32), columns=[f'x_b{i:02d}' for i in range(25)])], axis=1)
    rows.append(f)
    # hourly 31.6 Hz level over all observed minutes
    t = gr['t0'] + pd.to_timedelta(np.arange(len(gr['X'])), unit='min')
    x0 = gr['X'][:, 0].astype(np.float64); ok = np.isfinite(x0) & ~gr['bad']
    h = pd.DataFrame(dict(hour=t[ok].floor('h'), e=10 ** (x0[ok] / 10))).groupby('hour').agg(e=('e', 'mean'), minutes=('e', 'size')).reset_index()
    h['level_316'] = 10 * np.log10(h.e); h['station'] = gr['station']; h['recorder'] = gr['recorder']
    hours.append(h.drop(columns='e'))
    print(gr['station'], gr['recorder'][:30], len(f), flush=True)
F = pd.concat(rows, ignore_index=True)
assert len(F) == len(D)
F.to_parquet('results/window_features.parquet'); pd.concat(hours, ignore_index=True).to_parquet('results/hourly_316.parquet')
print('windows', len(F), 'proxy', round(F.proxy.mean(), 4), 'spike', int(F.spike.sum()))
