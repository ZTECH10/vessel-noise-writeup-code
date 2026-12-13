"""R14 Round-1 pre-registered rules applied exactly (adversarial review #2), on the corrected windows (R1).
For each rule: what it said, the outcome, the wording it forces, and any departure.
Usage: python scripts/21_round1_rules.py      Output: results/round1_rules.json
"""
import json
import numpy as np

wk, sh, ea = (json.load(open(f'results/{f}.json')) for f in ('weekly_cycle', 'passage_shape', 'edge_artefacts'))
rules = []
# 1 weekly cycle
p = wk['pooled']['ev5']
rules.append(dict(rule='Weekly cycle: signature = pooled p < .05 with no level cycle; null = pooled p >= .05',
                  outcome=dict(pooled_p_free=p['p_free'], pooled_p_within_week=p['p_within_week'], level_p_within_week=wk['pooled']['level']['p_within_week']),
                  forced_wording='Null: event rates show no weekly cycle.' if min(p['p_free'], p['p_within_week']) >= .05 else 'Weekly cycle present.',
                  departure='Within-week shuffle added after the level control came out at p ~ 1 (round 1); exploratory.'))
# 2 passage shape
m = sh['metrics']
nulls = [k for k, v in m.items() if v['ci95'][0] <= 0 <= v['ci95'][1]]
rules.append(dict(rule='Passage shape: null = effect-size intervals include 0',
                  outcome={k: dict(difference=v['difference'], ci95=v['ci95']) for k, v in m.items()},
                  forced_wording=f"Null for {', '.join(nulls)}; peak-to-edge rise smaller in events (opposite of the expected sign); "
                                 "events broader in frequency and slightly more central. Read as: events do not look more like passages than matched windows.",
                  departure=None))
# 3 edge artefacts: weekly / hourly per recorder after trimming (Holm)
tt = ea['tests']['trim_24h']; tu = ea['tests']['untrimmed']
wsig_u = {k: v['weekly']['p_holm'] for k, v in tu.items() if v['weekly'] and v['weekly']['p_holm'] < .05}
wsig_t = {k: v['weekly']['p_holm'] for k, v in tt.items() if v['weekly'] and v['weekly']['p_holm'] < .05}
hsig_u = {k: v['hourly']['p_holm'] for k, v in tu.items() if v['hourly'] and v['hourly']['p_holm'] < .05}
hsig_t = {k: (v['hourly']['p_holm'], v['hourly']['peak_hour']) for k, v in tt.items() if v['hourly'] and v['hourly']['p_holm'] < .05}
rules.append(dict(rule='Edge artefacts: effects that do not survive the 24-h trim with Holm p < .05 are called recording-schedule artefacts and '
                       'lose any human-activity reading; effects that survive are supporting evidence only',
                  outcome=dict(weekly_untrimmed_holm_sig=wsig_u, weekly_trimmed_holm_sig=wsig_t, hourly_untrimmed_holm_sig=hsig_u,
                               hourly_trimmed_holm_sig=hsig_t, pooled_06h_untrimmed=ea['hour_pct']['untrimmed'], pooled_06h_trimmed=ea['hour_pct']['trim_24h']),
                  forced_wording=('Weekday effects: ' + ('none survives the trim; any untrimmed weekday excess is described as a recording-schedule artefact, with no '
                                  'human-activity reading. ' if not wsig_t else f'{list(wsig_t)} survive: supporting evidence only. ')
                                  + 'Hour of day: ' + (', '.join(f"{k.split(' | ')[0]} (peak {h:02d}:00, Holm {q:.3f})" for k, (q, h) in hsig_t.items())
                                                       + ' survive the trim: supporting evidence only; all other daily peaks, including the pooled 06:00 peak, '
                                                         'are described as recording-schedule artefacts.' if hsig_t else 'no daily peak survives: artefact wording.')),
                  departure='Round 1 wrote "not an artefact of when the recorder was switched on" for the Richards Bay Sunday excess although Holm was .066; '
                            'that sentence is withdrawn under this rule.'))
# 4 trimmed rates
st = ea['stations']
moved = {k: dict(untrimmed=v['untrimmed'], trimmed_24h=v['trim_24h']) for k, v in st.items()
         if v['windows_trim_24h'] > 0 and v['untrimmed'] > 0 and abs(v['trim_24h'] - v['untrimmed']) / v['untrimmed'] > .15}
gone = [k for k, v in st.items() if v['windows_trim_24h'] == 0]
rules.append(dict(rule='Station rates: if edge windows inflate station rates, Table 2 uses trimmed rates',
                  outcome=dict(pooled_untrimmed=ea['rates']['all'], pooled_trimmed=ea['rates']['interior_24h'], stations_changed_over_15pct=moved,
                               stations_without_trimmed_windows=gone),
                  forced_wording='Table 2 reports the 24-h-trimmed rate next to the untrimmed one; stations whose recordings come in segments of at most '
                                 'two days have no trimmed rate.' if moved else 'Untrimmed rates stand.',
                  departure='Round 1 kept untrimmed rates in Table 2 although St Croix and Saldanha Bay fell by more than 15% after trimming; corrected here.'))
out = dict(applied_on='corrected windows (R1 Nyquist fix)', rules=rules)
json.dump(out, open('results/round1_rules.json', 'w'), indent=1, default=float)
for r in rules: print('-', r['rule'][:70], '\n   ->', r['forced_wording'][:400], '\n   departure:', r['departure'])
print(json.dumps(rules[3]['outcome'], indent=1, default=float))
