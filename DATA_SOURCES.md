# Data sources

All series are weekly influenza-like-illness (ILI) percentages. The files in `data/` are the snapshots used for the
reported run (columns: `date, region, ili_percent, week_system, data_source`).

| File | Benchmark | Series | Source |
|---|---|---|---|
| `data/cdc_ilinet_snapshot.csv` | CDC ILINet (USA) | 10 HHS regions, weekly from 2010-01-04 to 2026, 881 weeks per region (8,810 records) | CDC FluView / ILINet, retrieved through the Delphi Epidata API (v5, source `fluview_ilinet`, signal `wili`) |
| `data/ecdc_ili_panel.csv` | ECDC ERVISS (Europe) | 10 countries, 2 test seasons | ECDC respiratory-virus weekly data, file `ILIARIRates.csv` (https://github.com/EU-ECDC/Respiratory_viruses_weekly_data), ILI rates normalised per country (see `src/make_ecdc_panel.py`) |
| `data/taiwan_ili_panel.csv` | Taiwan NIDSS | 6 regional series, 5 test seasons; the source ends in 2018 week 10 | Taiwan CDC NIDSS, through the Delphi Epidata API (source `nidss_flu`) |
| `data/korea_ili_panel.csv` | Korea KCDC | one national series, 12 test seasons; the source ends in 2020 week 44 | Korea Disease Control and Prevention Agency ILI surveillance, through the Delphi Epidata API (source `kcdc_ili`) |

`results/us/backfill/` was computed from the as-published CDC vintages (Delphi source `fluview`, issues with lags 0 to 5;
56,040 records). The raw vintage download is not stored here (it is re-downloaded by the `us_backfill` stage); its coverage
is in `vintage_coverage.csv` and `backfill_status.json`.

Citations
* Centers for Disease Control and Prevention. U.S. influenza surveillance: purpose and methods (FluView, ILINet).
  https://www.cdc.gov/fluview/overview/index.html
* Delphi Research Group, Carnegie Mellon University. Delphi Epidata API (v5). https://cmu-delphi.github.io/delphi-epidata/
* European Centre for Disease Prevention and Control. European Respiratory Virus Surveillance Summary (ERVISS).
* Taiwan Centers for Disease Control. National Infectious Disease Statistics System (NIDSS).
* Korea Disease Control and Prevention Agency. Influenza-like illness surveillance (KCDC).

Please check each provider's terms of use before redistributing the raw data. The Delphi Taiwan and Korea sources are
paused, so a re-download returns the same historical weeks.
