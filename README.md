# HATCN-Ensemble

Code for the manuscript **"HATCN-Ensemble: A Hybrid Attention-Based Temporal Convolutional Network with Adaptive Ensemble Fusion for Multi-Regional Influenza-Like Illness Forecasting"** (submitted to *Scientific Reports*).

The pipeline forecasts weekly influenza-like illness (ILI) for the ten US HHS regions at horizons of 1–4 weeks. It uses causal features, rolling-origin evaluation, three HATCN experts, linear and tree-based experts, per-horizon stacking toward a linear anchor, and conformal prediction intervals with online recalibration.

## Repository layout

| Path | Content |
|---|---|
| `src/hatcn_ensemble.py` | Main pipeline: data loading, causal features, rolling-origin folds, HATCN-Standard / -AF / -R experts, baselines, ensemble fusion, conformal intervals, stress tests, statistics (paired block bootstrap, Diebold–Mariano with Holm) |
| `src/extra_analyses.py` | Clustering sensitivity, ARIMA and GRU baselines, online conformal recalibration. It imports `hatcn_ensemble.py` |
| `src/synthetic_audit.py` | Generates the synthetic panel and runs the leakage audit (numpy, pandas, scikit-learn only) |
| `scripts/run_all.sh` | Runs all analyses (`real`, `synthetic` or `all`) |
| `docs/CODE_AVAILABILITY.md` | Code-availability statement for the manuscript |

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Python 3.10 or newer (tested with 3.13, TensorFlow 2.21) is required. The neural models use TensorFlow/Keras; a GPU is optional but speeds up training.

## Data

* **Real data (CDC ILINet).** Weighted ILI (`signal=wili`, `source=fluview_ilinet`) for HHS regions 1–10 is downloaded from the Delphi Epidata API v5 (`https://delphi.cmu.edu/epidata/v5`). No data files are stored in this repository. The first run saves the download to the file given by `--cache-csv`; later runs reuse it. An API key is optional (`DELPHI_EPIDATA_TOKEN`). The data are the current revised snapshot (not as-of vintages), so values can differ slightly if ILINet has been revised since the manuscript runs.
* **Synthetic data.** `src/synthetic_audit.py` generates the 10-region, 522-week synthetic panel (benchmark and leakage audit only). Seeds are fixed.

## Usage

```bash
# everything (fast settings: 3 seeds, 60 epochs, 100 trees, 500 bootstrap draws)
bash scripts/run_all.sh all

# only the real-data or only the synthetic analyses
bash scripts/run_all.sh real
bash scripts/run_all.sh synthetic

# settings for the final tables
SEEDS=42,43,44 EPOCHS=120 TREES=200 BOOT=1000 bash scripts/run_all.sh real
```

Single commands:

```bash
python src/hatcn_ensemble.py --data-mode real_cdc --cache-csv cdc_snapshot.csv --drop-last-weeks 2 \
       --seeds 42,43,44 --output-dir flu_output_full
python src/extra_analyses.py --tasks cluster,baselines,conformal --data-mode real_cdc \
       --cache-csv cdc_snapshot.csv --drop-last-weeks 2 --existing-dir flu_output_full \
       --output-dir flu_output_pending
python src/hatcn_ensemble.py --help      # all options
```

Defaults of the main script follow the manuscript: window length `L=16`, horizon `H=4`, reporting delay 1 week, rolling test seasons 2019–20, 2022–23, 2023–24, 2024–25 and 2025–26, validation-based feature-set selection (nested sets 9/24/30/40 on the CDC data). `scripts/run_all.sh` uses seeds 42–44 and drops the last 2 provisional weeks (`--drop-last-weeks 2`); the script default is seeds 42–46 and no dropped weeks.

## Outputs

Each run writes to its `--output-dir`: `multi_seed_metrics.csv`, `multi_seed_summary.csv`, an `aggregate/` folder with the summary tables, one `seed_<n>/` folder per seed and `plots/` (unless `--no-plots`).

## Reproducibility notes

* Seeds are set per run. Neural-network results can still differ slightly across TensorFlow versions and hardware.
* Scaling, feature screening, clustering, PCA, model selection and conformal calibration use training or validation data only.
* The full real-data run is compute-intensive. The manuscript runs were done on an HPC cluster.

## Citation and licence

See `CITATION.cff`. The code is released under the MIT licence (`LICENSE`).
