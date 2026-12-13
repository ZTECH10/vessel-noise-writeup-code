# Data licences

The code in this archive is MIT-licensed (`LICENSE`). The data it reads are not part of that licence. Each source keeps its own
terms, and so do the files in `results/` that are derived from it.

| Source | Used for | Licence | Shipped here? |
|---|---|---|---|
| South African real acoustics (`South_African_Real_Acoustics`), Zindi "Underwater Vessel Noise Challenge by the French Embassy in South Africa" | backgrounds for training and held-out mixtures; every real-data analysis | Challenge data under the challenge's terms. Its README grants no right to redistribute it | **No.** Download it from the challenge's Data tab on Zindi (sign-in and acceptance of the challenge rules required). `results/` holds only summary statistics derived from it (rates, percentiles, block and window identifiers), no minute records |
| VTUAD (rebuilt) v1.3.2, Yuan et al. 2026, Zenodo, https://doi.org/10.5281/zenodo.23037895 (recordings from Ocean Networks Canada) | ship passages and non-ship ocean sound added to the mixtures | CC BY 4.0 | Only the clip index (`pipeline/vtuad_index.csv`, `colab/kit/vtuad_index.csv`, from the VTUAD metadata). The audio is downloaded from Zenodo |
| Ocean Networks Canada, Oceans 3.0 hydrophone audio and AIS logs 2016–2017, https://doi.org/10.17616/R3RW43 | the audio reaches us through VTUAD; the ONC AIS log was used once, by our earlier pipeline, to audit VTUAD's labels (no label changed; never a model input) | CC BY 4.0 | **No.** Only the audit's three group counts (`results/ais_audit_counts.json`) |
| Global Fishing Watch, AIS vessel presence (`public-global-presence`), GFW API v3, https://globalfishingwatch.org/our-apis/ | only to check results: the AIS check in Figure 5d–e (PREREG_GFW.md); never in training | CC BY-NC 4.0 (non-commercial use only), attribution "Powered by Global Fishing Watch" | **No download and no daily vessel counts.** Only the aggregate statistics the paper reads (`results/gfw_validation.json`, `results/gfw_clock_offset.json`, `results/gfw_band_spectrum.csv`: correlations, lags, counts of recorders and days); they remain under CC BY-NC 4.0. `scripts/51_gfw_vs_acoustics.py` rebuilds them, and the daily table `results/gfw_daily.csv`, from your own GFW download |
| Natural Earth 1:10m coastline, https://www.naturalearthdata.com | map outlines | Public domain | Yes: `wu/coast_sa_natural_earth_10m.json` (a clipped extract) |

These four external datasets are listed exactly as declared on the challenge forum.

Shipped `results/` files derived from the South African data are aggregates the paper's tables, figures and maps are rebuilt from (rates, interval bounds, per-recorder quality-control counts, block and window identifiers), never minute records or band levels per minute. Two aggregate files that no paper table or figure reads are left out: `results/percentile_spectra.json|csv` (L5/L50/L95 per recorder and band; rebuilt by `scripts/22_qc_spectra.py` and `scripts/33_appendix_csv.py`) and `results/gfw_daily.csv` (rebuilt by `scripts/51_gfw_vs_acoustics.py`).

## Attribution

- VTUAD: Yuan et al. (2026), *VTUAD (rebuilt) v1.3.2*, Zenodo, doi:10.5281/zenodo.23037895, CC BY 4.0. Recordings: Ocean
  Networks Canada.
- Ocean Networks Canada: "Data from Ocean Networks Canada Society, Oceans 3.0 data archive, doi:10.17616/R3RW43", CC BY 4.0.
- Global Fishing Watch: **Powered by Global Fishing Watch.** Global Fishing Watch (2026), AIS vessel presence
  (public-global-presence), GFW API v3, Copyright 2026 Global Fishing Watch, Inc., https://globalfishingwatch.org, CC BY-NC 4.0.
  Any use of the GFW-derived files must be non-commercial and must keep this attribution.
- Natural Earth: "Made with Natural Earth. Free vector and raster map data @ naturalearthdata.com."

## Other inputs

- No pretrained models. The 21 trained models (Hugging Face dataset; link provided at the challenge close) were trained by us
  on the data above; they inherit no third-party model licence.
- No South African AIS in training; Global Fishing Watch AIS used only to check results. The challenge's `Test.csv` is read
  by no step.
- External data were declared on the challenge forum (26 Nov 2026: VTUAD and ONC; 10 Dec 2026: Global Fishing Watch and
  Natural Earth).
