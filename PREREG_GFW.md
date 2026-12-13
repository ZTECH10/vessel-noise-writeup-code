# Pre-registration: do our acoustic indicators follow AIS vessel traffic? (Global Fishing Watch presence)

Written 2026-12-10 11:12 (laptop clock; git commit times are the record), before any Global Fishing Watch (GFW) vessel-presence data was downloaded or
looked at. Committed on its own before any result exists. Scripts: `scripts/50_gfw_presence.py` (download and cache),
`scripts/51_gfw_vs_acoustics.py` (analysis). Results: `results/gfw_daily.csv`, `results/gfw_validation.json`
(sections `confirmatory` and `exploratory`), `results/gfw_clock_offset.json`, `results/gfw_band_spectrum.csv`,
`figures/fig_gfw.png`. Any departure from this text is listed under `departures` in `results/gfw_validation.json`.

Data source: GFW AIS vessel presence, dataset `public-global-presence:latest`, 4Wings report API, spatial resolution HIGH
(0.01° cells), grouped by vessel id. Global Fishing Watch, CC BY-NC 4.0. AIS presence is not an acoustic label: small craft
without transponders are missing, and satellite AIS has gaps near busy ports.

## Common set-up
- **Stations and coordinates**: `stations.csv` of the released South African data (working site-level coordinates, not
  verified recorder positions). Saldanha Bay (13) has two candidates: the bay candidate (−33.0472, 17.9546) is used in the
  pooled analysis; the alternative (−33.08636, 17.89876) is analysed and reported separately, and the pooled results are
  recomputed with it as a sensitivity check.
- **Regions**: primary = square box of half-width 10 km (20 × 20 km) centred on the station coordinate; sensitivity =
  half-width 25 km. A GFW cell counts when its centre lies in the region. One 25-km box per station (one box covering both
  Saldanha candidates) is downloaded; smaller regions are cut from it locally.
- **Day**: UTC date. The acoustic timestamps keep the export clock, whose timezone is unverified (South Africa is UTC+2).
  A shift of ≤ 2 h moves at most 2 of 24 hours into the neighbouring day, so daily results change little; E1 below estimates
  the offset.
- **Acoustic days**: per recorder, a day counts if it has ≥ 12 observed hours (minutes with finite levels that pass the
  loader's quality flags, `wu/sa_lib.py`). Only dates within GFW presence coverage are used (checked from the API before
  the analysis; expected to start 2012 or later, which covers every recording, 2015–2025).
- **Presence metrics per day** (in the region): (P1, primary) distinct vessels = number of distinct GFW vessel ids with any
  presence; (P2) vessel-hours = sum of presence hours.
- **Acoustic metrics per day** (within each recorder):
  - A1 (H1 primary): daily median of the minute level of the energy mean of the 63.1 and 125.9 Hz decidecade bands (dB),
    minus the recorder's median of its daily medians. Secondary: the same for 63 Hz alone and 125 Hz alone; and A1b =
    L50 − L90 of the same minute level within the day (dB).
  - A2 (H2): model detections per observed hour = number of 15-minute windows with evidence > 0.5 that day / (sum of the
    windows' observed minutes / 60), from `results/real_windows_G3.parquet` (8-model ensemble).
  - A3 (H3): the tuned energy rule's daily mean share (floor = 80th percentile of each band over the window's minutes,
    tuned on training time; as in `scripts/35_pressure_map.py`), over the same windows.
- **Statistic**: within-recorder Spearman ρ between daily presence and each acoustic metric. Recorders with < 10 qualifying
  days are reported but not pooled. A recorder unit that moved between stations is one recorder per station.
- **Pooling**: weighted mean of within-recorder ρ, weights = days. 95% CI: station-cluster bootstrap (stations resampled
  with replacement, all their recorders kept together; 2,000 draws; seed 0).
- **Season control**: permutation null that shuffles presence values among the days of the same recorder and the same
  year-month (so season and slow drift are kept), recomputing the pooled weighted ρ; 1,999 draws; p one-sided (ρ > 0) for
  H1 and H3, two-sided for H2. Per-recorder permutation p also reported.

## Confirmatory hypotheses and decision rules (primary presence metric P1, primary region 10 km, bay coordinate)
- **H1**: daily vessel presence correlates positively with daily shipping-band sound (A1).
  Supported if pooled ρ ≥ 0.15 with CI lower bound > 0. Contradicted if pooled ρ ≤ 0 with CI upper bound < 0.15.
  Else inconclusive.
- **H2**: daily model detections (A2) do NOT follow vessel presence.
  Supported if |pooled ρ| ≤ 0.10 and the CI lies inside ±0.15. Rejected (detections do follow presence) if pooled ρ ≥ 0.15
  with CI lower bound > 0. Else inconclusive.
- **H3** (secondary): the energy rule's daily mean share (A3) follows presence weakly. Supported if 0 < pooled ρ < 0.15 with
  CI lower bound > 0 ("weakly"); "follows presence" if ρ ≥ 0.15 with CI > 0; "does not follow" if CI includes 0.
- The same three are reported with P2 and with the 25-km region (sensitivity; they do not change the decisions).

**Expectations.** H1 positive at the busier sites (Richards Bay, Durban, Saldanha), pooled ρ around 0.2–0.4, smaller at
remote sites (Bird Island, St Croix, St Francis). H2: pooled ρ near 0 (|ρ| < 0.1), because the model was built to find
added passages over a recorder-relative background and the real-data detection rates did not track port activity.
H3: small positive ρ (0.05–0.15).

## Exploratory analyses (labelled exploratory; written before any data was downloaded; they do not change H1–H3)
- **E1 Clock offset.** If the API serves `temporal-resolution=HOURLY` for this dataset (checked by one small request), pull
  hourly presence for the best-covered recorders (Richards Bay's three units, Saldanha's two, St Croix's units, Durban). If
  hourly is not served, E1 is skipped and E3 uses daily resolution. Hourly presence: (i) distinct vessels within a 5 km
  circle; (ii) distance-weighted Σ hours / max(d, 1 km) over cells within 25 km. Hourly acoustic: energy mean of the
  63.1 + 125.9 Hz bands over the hour's observed minutes (≥ 30 minutes needed), in dB. Both series de-seasoned: minus a
  centred 7-day running median, then minus the recorder's mean by hour of day (removes diurnal cycles that would otherwise
  align at any lag). Cross-correlation: Spearman ρ between presence at UTC hour t and acoustic level at export hour t + L,
  L = −12 … +12 h. L* = lag of maximum ρ; 95% CI by a day-block bootstrap (whole days resampled, 500 draws). The export clock
  equals UTC + L*. **Stated in advance**: the natural hypotheses are L* = +2 h (export clock = South African time, UTC+2) or
  L* = 0 (UTC). Expected signature of a real offset: a peak that stands clearly above lags ±3 h away, at the same L* across
  units (within ±1 h). A flat or broad curve means the offset cannot be resolved from these data.
- **E2 Band spectrum.** Within-recorder Spearman ρ between daily presence (P1, 10 km) and the daily median level of each of
  the 25 decidecade bands (31.6 Hz – 7.9 kHz), pooled as above; hourly at L* if E1 gives one. Expected shipping signature:
  highest ρ at 31.6–250 Hz, falling above 1 kHz.
- **E3 Event alignment.** For hours with a model detection (any window with evidence > 0.5 starting in that hour) and, as a
  model-free comparison, hours with a passage-like rise (`wu.realwin.proxy`: ≥ 2 consecutive minutes > 3 dB above the
  window's median broadband level): probability that ≥ 1 AIS vessel is within 5 km in the same hour (hours aligned by L*
  from E1 if its CI excludes the alternative hypothesis, else reported at both L = 0 and L = +2), versus hours without a
  detection of the same recorder and year-month. Mantel–Haenszel risk ratio over recorder × month strata, 95% CI by a
  day-cluster bootstrap. Expectation: risk ratio ≈ 1 for detections (consistent with H2), modestly > 1 for rises.
- **E4 Robustness.** H1–H3 statistics with: circles of 5/10/25 km; distance-weighted presence; presence lagged −1/0/+1 day;
  ρ after removing recorder × weekday and recorder × month means (rank residuals); P1 vs P2; Benjamini–Hochberg (and Holm)
  over recorders' permutation p. Expected: H1 sign stable across radii, strongest at lag 0.
- **E5 Coverage.** Per station: overlapping days, days with ≥ 1 vessel, median vessels per day, median vessel-hours. Sanity
  check: Richards Bay and Durban (ports) should show many more vessels per day than Bird Island, St Croix or St Francis.

## Amendment 1 — 2026-12-10 11:14 (laptop clock), after probing the API, before downloading the analysis data
Probing (four 2-day requests at Richards Bay, March 2024; looked at only for format) showed: the dataset is
`public-global-presence:v5.0`, coverage 2012-01-01 to 2026-12-06 (covers every recording); the report endpoint answers
`group-by=VESSEL_ID` and `group-by=MMSI` with HTTP 404 "This feature is temporarily unavailable because of infrastructure
constraints and an upstream data dependency issue"; `group-by=FLAG` works at DAILY and at HOURLY resolution. At HOURLY
resolution each row is a 0.01° cell × hour × flag with `vesselIDs` = `hours` = number of vessels whose hourly position falls in
that cell (GFW presence keeps one position per vessel per hour), so the sum over cells in an hour is the number of vessels
present in the region in that hour, exactly. Vessel identities are not available, so distinct vessels per day cannot be
counted. Changes, fixed now:
- All presence data is pulled at HOURLY resolution, group-by FLAG, 25-km half-width box per station (one box covering both
  Saldanha candidates); daily values are derived from the hourly rows. This also serves E1 for every recorder, not only the
  best-covered ones.
- **P1 (primary) becomes "peak vessels"**: the maximum over the day's 24 UTC hours of the number of vessels present in the
  region (a lower bound on distinct vessels per day). P2 (vessel-hours per day = sum over hours of vessels present) is
  unchanged and is reported beside P1 for every decision. The decision rules are unchanged.
- E1/E3 "vessels within 5 km" = vessels whose hourly cell centre lies within 5 km of the station coordinate.

## Amendment 2 — 2026-12-10 11:30 (laptop clock), POST-HOC, written after seeing the first run's results
The first run gave (unchanged and reported as the confirmatory result): H1 pooled ρ −0.006 (CI −0.08 to 0.20, inconclusive);
H2 0.031 (−0.005 to 0.134, supported); H3 0.102 (−0.09 to 0.17, CI includes 0); E1 pooled lag +2 h. It also showed three
things the pre-registration did not foresee. The checks below are labelled **post-hoc** in the result files; they cannot
change H1–H3.
- **Duty-cycled recorders dropped.** St Francis (5 of every 20 minutes recorded), Cape Recife and Riy Banks never reach 12
  observed hours a day, so the ≥ 12-hour rule removes them. Post-hoc P-a: H1–H3 with days that have an observed minute in ≥ 12
  distinct clock hours (adds St Francis). Expectation: little change; St Francis traffic is light (a few vessels in 25 km).
- **Anchored ships dominate the counts.** At Richards Bay, St Croix (Algoa Bay anchorage) and Saldanha the 10-km box holds a
  median of 20–30 vessels at the peak hour; most are probably at anchor, and an anchored ship is quiet at 63–125 Hz compared
  with a moving one. Post-hoc P-b (mechanism test): "moving vessels" per hour = Σ over cells of max(0, vessels in the cell this
  hour − vessels in its 3 × 3 cell neighbourhood the previous hour) (a vessel that moved more than ~1.5 km in the hour; AIS gaps
  inflate it). Daily: peak and sum of moving vessels in the 10-km box; H1–H3 statistics with them. Expectation if the H1 null is
  caused by anchored ships: pooled ρ for H1 rises above the total-presence value (≥ 0.10); if it stays near 0, anchored ships
  are not the explanation.
- **E3 has a ceiling.** ≥ 1 vessel lies within 5 km in 93% of all hours, so the risk ratio cannot move. Post-hoc P-c: in each
  recorder × year-month, the percentile of the hour's vessel presence (distance-weighted, 25 km; and moving vessels within
  10 km) at lag +2 h; mean percentile in detection hours and in rise hours vs 0.5, 95% CI by a day-cluster bootstrap.
  Expectation: ≈ 0.5 for detections, slightly above 0.5 for rises.
- **Clock shift for the daily analysis.** Given E1's +2 h, post-hoc P-d: H1–H3 with the acoustic day taken as export time
  − 2 h (UTC days). Expectation: within ±0.03 of the unshifted values.
