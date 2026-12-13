"""Tables that back the paper but are not printed in it (the appendix is kept short): written to results/ as CSV.
  station_month_rates.csv   detections, observed hours and rate per station and month (all time)
  percentile_spectra.csv    L5 / L50 / L95 per recorder unit and band (dB re unknown reference)
  heldout_by_station.csv    held-out error by station (with day-resampled interval) and by added share
  band_evidence.csv         per band: share of window energy, band hiding on mixtures and on real detections, excess vs controls
(recorder_rates.csv, the per-unit rates, is written by scripts/31_station_summary.py.)
Usage: python scripts/33_appendix_csv.py
"""
import json
import numpy as np, pandas as pd

J = lambda f: json.load(open(f'results/{f}'))
D = pd.read_parquet('results/real_windows_G3.parquet'); D['ev'] = D.evidence > .5; D['month'] = D.t_start.dt.to_period('M').astype(str)
m = D.groupby(['station', 'month']).agg(windows=('ev', 'size'), detections=('ev', 'sum'), obs_hours=('n_obs', lambda x: x.sum() / 60)).reset_index()
m['per_obs_hour'] = m.detections / m.obs_hours; m.round(4).to_csv('results/station_month_rates.csv', index=False)
PS = J('percentile_spectra.json'); rows = []
for k, v in PS['recorders'].items():
    st, rec = k.split(' | ')
    for i, b in enumerate(PS['bands']): rows.append(dict(station=st, recorder=rec, band_hz=b, L95=v['L95'][i], L50=v['L50'][i], L5=v['L5'][i]))
pd.DataFrame(rows).round(2).to_csv('results/percentile_spectra.csv', index=False)
hb = J('heldout_blocks.json'); rows = []
for k, v in hb['by_station'].items():
    rows.append(dict(kind='station', key=k, n=v['n'], days=v['days'], error=v['ens'], ci_lo=v['ci_day'][0] if v['days'] >= 5 else None,
                     ci_hi=v['ci_day'][1] if v['days'] >= 5 else None, always_zero=v['zero'], threshold_tuned=v['thr_tuned']))
for k, v in hb['by_share_bin'].items():
    rows.append(dict(kind='added share', key=k, n=v['n'], error=v['ens'], threshold_tuned=v['thr_tuned']))
pd.DataFrame(rows).round(4).to_csv('results/heldout_by_station.csv', index=False)
h, mw, eb = J('heldout_B2.json'), J('metric_weighting.json'), J('event_bands.json')
pd.DataFrame(dict(band_hz=mw['bands_hz'], energy_share_heldout=mw['energy_share_heldout'], energy_share_real=mw['energy_share_real'],
                  hiding_change_share_heldout=h['band_occlusion_mean_abs_change'],
                  hiding_change_evidence_real=eb['occlusion_real_events']['evidence_mean_abs_change'],
                  excess_vs_controls_db=eb['band_excess']['difference'], excess_ci_lo=eb['band_excess']['ci95'][0],
                  excess_ci_hi=eb['band_excess']['ci95'][1])).round(4).to_csv('results/band_evidence.csv', index=False)
print('written')
