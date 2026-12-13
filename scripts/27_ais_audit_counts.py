"""File-backed counts of our earlier pipeline's AIS label audit of VTUAD (ONC AIS log; used for this audit only, never in training).
Reads the main repository's audit table (not shipped: it holds ONC AIS positions) and writes the three group counts.
Usage: python scripts/27_ais_audit_counts.py --ais <main repo>/docs/results/ais_check_all.csv     Output: results/ais_audit_counts.json
"""
import argparse, json, os
import pandas as pd

ap = argparse.ArgumentParser(); ap.add_argument('--ais', required=True); a = ap.parse_args()
d = pd.read_csv(a.ais)
out = dict(source='main repository docs/results/ais_check_all.csv (column mmsi_within_4km: distinct AIS vessels within 4 km of the VTUAD hydrophone during the clip)',
           source_file=os.path.basename(a.ais), rows=int(len(d)), groups={})
for g, s in d.groupby('group'):
    r = dict(clips=int(len(s)), with_ais_vessel_within_4km=int((s.mmsi_within_4km > 0).sum()), without=int((s.mmsi_within_4km == 0).sum()))
    if g == 'vessel (all)': r['without_by_label'] = s[s.mmsi_within_4km == 0].label.value_counts().to_dict()
    out['groups'][g] = r
json.dump(out, open('results/ais_audit_counts.json', 'w'), indent=1); print(json.dumps(out, indent=1))
