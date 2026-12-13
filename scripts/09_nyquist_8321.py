"""R1 Nyquist fix. Unit URN_8321 samples at 12 kHz (Nyquist 6 kHz): the 7.9 kHz band lies wholly above Nyquist and the 6.3 kHz
band straddles it, so finite values there cannot be acoustic. Training blanked these two bands for 12 kHz recorders half the
time; round-1 inference fed them. We blank them and rerun this unit's windows with all 8 models.

Pre-registered (CHANGELOG.md, R1): the corrected windows replace the originals in every real-data number whatever the direction.
Checks: the unit's windows are rebuilt exactly (same starts as the round-1 file) and the unblanked rerun reproduces the stored
predictions before the blanked run is used.
Usage: python scripts/09_nyquist_8321.py --data $SA --runs <8 run dirs>
Output: results/nyquist_8321.json; results/real_windows_G3.parquet (corrected; round-1 copy kept as real_windows_G3_round1.parquet)
"""
import argparse, json, os, shutil, sys
import numpy as np, pandas as pd, torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from wu.realwin import iter_recorders, window_keep, stack, blank_above_nyquist, load_models, run_models, rate_of

torch.set_num_threads(int(os.environ.get('NT', 2)))
ap = argparse.ArgumentParser()
ap.add_argument('--data', required=True); ap.add_argument('--runs', nargs='+', required=True)
ap.add_argument('--device', default='mps' if torch.backends.mps.is_available() else 'cpu')
a = ap.parse_args()
R0, R1 = 'results/real_windows_G3_round1.parquet', 'results/real_windows_G3.parquet'
if not os.path.exists(R0): shutil.copy(R1, R0)
D = pd.read_parquet(R0)
twelve = sorted({r for r in D.recorder.unique() if rate_of(r) == 12000})
print('12 kHz recorders:', twelve)
models = load_models(a.runs, a.device)
out = dict(recorders=twelve, units={})
D2 = D.copy()
for gr in iter_recorders(a.data, recorders=set(twelve)):
    keep = window_keep(gr['X'], gr['bad'])
    ts = gr['t0'] + pd.to_timedelta(keep, unit='min')
    k = (D.station == gr['station']) & (D.recorder == gr['recorder'])
    assert np.array_equal(np.sort(D.loc[k, 't_start'].to_numpy()), np.sort(ts.to_numpy())), 'window starts differ from round 1'
    W = stack(gr['X'], keep)
    S0, P0 = run_models(models, W, a.device)
    old = D.loc[k].set_index('t_start').loc[ts]
    rep = float(np.abs(S0.mean(0) - old.share.to_numpy()).max()), float(np.abs(P0.mean(0) - old.evidence.to_numpy()).max())
    Wb = blank_above_nyquist(W, gr['recorder'])
    S1, P1 = run_models(models, Wb, a.device)
    e0, e1 = old.evidence.to_numpy() > .5, P1.mean(0) > .5
    key = f"{gr['station']} | {gr['recorder']}"
    out['units'][key] = dict(windows=int(len(W)), reproduce_max_abs_diff_share=rep[0], reproduce_max_abs_diff_evidence=rep[1],
                             share_mean_before=float(old.share.mean()), share_mean_after=float(S1.mean(0).mean()),
                             share_q999_before=float(old.share.quantile(.999)), share_q999_after=float(np.quantile(S1.mean(0), .999)),
                             evidence_mean_before=float(old.evidence.mean()), evidence_mean_after=float(P1.mean(0).mean()),
                             evidence_max_abs_change=float(np.abs(P1.mean(0) - old.evidence.to_numpy()).max()),
                             events_before=int(e0.sum()), events_after=int(e1.sum()), events_kept=int((e0 & e1).sum()),
                             events_lost=int((e0 & ~e1).sum()), events_new=int((~e0 & e1).sum()))
    idx = D2.index[k]
    order = pd.Series(np.arange(len(ts)), index=ts)
    pos = order.loc[D2.loc[idx, 't_start']].to_numpy()
    D2.loc[idx, 'share'] = S1.mean(0)[pos]; D2.loc[idx, 'share_sd'] = S1.std(0)[pos]; D2.loc[idx, 'evidence'] = P1.mean(0)[pos]
    print(key, out['units'][key], flush=True)
assert all(u['reproduce_max_abs_diff_evidence'] < 1e-4 for u in out['units'].values()), 'rerun does not reproduce round 1'


def station_rate(df, st):
    g = df[df.station == st]; return float((g.evidence > .5).sum() / g.n_obs.sum() * 1440)


for st in sorted({k.split(' | ')[0] for k in out['units']}):
    out.setdefault('station_rate_per_24h_obs', {})[st] = dict(before=station_rate(D, st), after=station_rate(D2, st),
                                                              events_before=int((D[D.station == st].evidence > .5).sum()),
                                                              events_after=int((D2[D2.station == st].evidence > .5).sum()))
out['all_events_before'] = int((D.evidence > .5).sum()); out['all_events_after'] = int((D2.evidence > .5).sum())
# Context added after the first run (not part of the pre-registered rule): false alarms on held-out mixtures from this unit,
# with the two bands blanked by the generator vs finite (needs the held-out files; skipped without them)
VAL = 'work/data/val_B2.npz' if os.path.exists('work/data/val_B2.npz') else os.environ.get('VAL', '')
if VAL and os.path.exists(VAL) and os.path.exists('results/heldout_preds.npz'):
    v = np.load(VAL); P = np.load('results/heldout_preds.npz'); Wd = pd.read_csv('results/heldout_windows.csv').sort_values('window')
    ev = P['evidence'].mean(0); pres = P['present'] > 0
    blank = np.isnan(v['dB'][:, :, 23:]).all(axis=(1, 2))
    u = Wd.recorder.isin(twelve).to_numpy()
    out['heldout_false_alarm_12k_unit'] = {nm: dict(no_ship=int((u & (blank == bl) & ~pres).sum()),
                                                     false_alarm=float((ev[u & (blank == bl) & ~pres] > .5).mean()),
                                                     hit=float((ev[u & (blank == bl) & pres] > .5).mean()))
                                           for nm, bl in (('bands blanked', True), ('bands finite', False))}
D2.to_parquet(R1)
json.dump(out, open('results/nyquist_8321.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != 'units'}, indent=1))
